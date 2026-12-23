"""Steps 2-3 of the player-aware model: train the transformer on points that say who is playing
and where, then measure what knowing that is worth.

It's the same network as before (transformer.py). What changed is the data: each training
example is one point, which starts with the tour, surface, serving side, server and receiver
(see tokenize_players.py). The model is only graded on the shots, never on guessing the context.

The model never learns a player by name. Each one is the average right- or left-hander plus what
their player card says (26 habits measured on training matches, see player_cards.py). Learning a
separate vector per name was tried first: it memorized the training matches and carried little over
to new ones.

"Name dropout": some of the time, a player in a training point is swapped for <righty> or <lefty>.
That teaches those tokens to mean "an average player", which the model falls back on for anyone
it has never seen.

Run:  python player_transformer.py               (tokenize if needed, train, evaluate)
      python player_transformer.py --skip-train  (evaluate the saved checkpoint)
"""
import argparse
import json
import os
import time
import numpy as np
import torch
import transformer as T
from torch.nn import Module, Parameter, Buffer
from tokenize_tennis import ROOT
from tokenize_players import OUT_DIR as TOK_DIR, CONTEXT, ROW_LEN

CKPT = os.path.join(ROOT, "checkpoints", "player_transformer.pt")
RESULTS = os.path.join(ROOT, "results", "player_results.json")
PAD, SERVER, RECEIVER = 0, 3, 4          # <pad>, and the columns that hold the two players


def parse_args():
    """Command-line options; run with -h to list them."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=2500, help="training steps (batches)")
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--batch-size", type=int, default=1024, help="points per batch")
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-3, help="starting learning rate; it falls to zero by the last step")
    p.add_argument("--name-dropout", type=float, default=0.1)
    p.add_argument("--device", default="auto", help="auto, cpu, mps (Apple GPU) or cuda")
    p.add_argument("--ckpt", default=CKPT, help="where to save (or load) the model")
    p.add_argument("--skip-train", action="store_true", help="load the checkpoint instead of training")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


class CardEmbedding(Module):
    """The embedding table, except that players get theirs from their card:
        player's vector = vector of <righty> or <lefty>  +  card @ W
    W has one row per trait and is shared by all players, so every point teaches the model about
    every player with similar habits. W starts at zero: at first, everyone is average."""
    def __init__(self, num_tokens, dim, hands, cards):
        super().__init__()
        self.weight = Parameter(torch.randn(num_tokens, dim))
        self.trait_weight = Parameter(torch.zeros(cards.shape[1], dim))
        spare = num_tokens - len(hands)          # the vocabulary is padded to a multiple of 64
        self.hands = Buffer(torch.cat([hands, torch.arange(len(hands), num_tokens)]))
        self.cards = Buffer(torch.cat([cards, torch.zeros(spare, cards.shape[1])]))

    def table(self):
        """Every token's vector, with the cards worked in."""
        return self.weight[self.hands] + self.cards @ self.trait_weight

    def forward(self, tokens):
        return self.weight[self.hands[tokens]] + self.cards[tokens] @ self.trait_weight


def save_plain(model, path):
    """Save the model as an ordinary transformer: once training is done, each player's vector is a
    fixed row of the embedding table, so nothing that uses the model needs to know about cards."""
    state = {k: v for k, v in model.state_dict().items() if not k.startswith("embedding.")}
    state["embedding.weight"] = model.embedding.table().detach()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"config": model.config, "state_dict": state}, path)


class PointLoader:
    """Feeds batches of whole points. Each batch is a random mix, handed over as a few groups of
    similar length so that little time is spent on padding.

    The groups of one batch belong together: train() adds up their gradients before each update.
    Updating after every group instead would go badly, because the shortest group is nearly all
    aces and faults and the longest has none, so the model would swing back and forth."""
    GROUPS = 4
    def __init__(self, split, batch_size, device, shuffle=False, seed=0, limit=None):
        self.rows = np.load(os.path.join(TOK_DIR, f"{split}.npy"), mmap_mode=None)
        self.device, self.batch_size, self.shuffle = device, batch_size, shuffle
        self.rng = np.random.default_rng(seed)
        if limit and limit < len(self.rows):
            self.rows = self.rows[np.sort(self.rng.choice(len(self.rows), limit, replace=False))]
        self.lengths = (self.rows != PAD).sum(axis=1)

    def __iter__(self):
        order = self.rng.permutation(len(self.rows)) if self.shuffle else np.arange(len(self.rows))
        for start in range(0, len(order), self.batch_size):
            pick = order[start:start + self.batch_size]
            pick = pick[np.argsort(self.lengths[pick], kind="stable")]
            yield [torch.from_numpy(self.rows[g, :self.lengths[g].max()].astype(np.int64)).to(self.device)
                   for g in np.array_split(pick, self.GROUPS) if len(g)]


def shot_loss(model, rows):
    """Average surprise over the shots of these points (context and padding don't count).
    Also returns how many shots that was."""
    x, y = rows[:, :-1], rows[:, 1:]
    keep = y != PAD
    keep[:, :CONTEXT - 1] = False
    return T.cross_entropy_loss(model(x).float(), y, keep), int(keep.sum())


def evaluate(model, loader, change=None):
    """Average loss over a whole split. `change` can edit the rows first, e.g. to hide the names."""
    total, count = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            for rows in batch:
                loss, n = shot_loss(model, change(rows.clone()) if change else rows)
                total, count = total + loss.item() * n, count + n
    return total / count


def hand_tokens(vocab, players):
    """For every token id: the <righty>/<lefty> id if it's a player, otherwise itself."""
    ids = {t: i for i, t in enumerate(vocab)}
    hands = np.arange(len(vocab))
    for p in players:
        hands[ids["player:" + p["name"]]] = ids[p["hand"]]
    return torch.from_numpy(hands)


def load_cards():
    """The player cards, measured first if that hasn't been done yet."""
    path = os.path.join(TOK_DIR, "cards.npy")
    if not os.path.exists(path):
        import player_cards
        player_cards.main()
    return np.load(path)


def train(model, args, vocab_hands, device):
    """The usual loop (predict, loss, gradients, step), plus name dropout and a falling learning rate."""
    opt = T.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.95))
    loader = PointLoader("train", args.batch_size, device, shuffle=True, seed=args.seed)
    val = PointLoader("val", 2048, device, limit=30000)
    best, step, start, history = float("inf"), 0, time.time(), []
    warmup = 200
    while step < args.steps:
        for batch in loader:
            opt.zero_grad()
            total = sum(int((rows[:, CONTEXT:] != PAD).sum()) for rows in batch)
            train_loss = 0.0
            for rows in batch:
                for column in (SERVER, RECEIVER):
                    hide = torch.rand(len(rows), device=device) < args.name_dropout
                    rows[:, column] = torch.where(hide, vocab_hands[rows[:, column]], rows[:, column])
                loss, n = shot_loss(model, rows)
                loss = loss * n / total          # each group counts by how many shots it has
                loss.backward()                  # gradients add up across the groups
                train_loss += loss.detach()
            opt.lr = args.lr * min((step + 1) / warmup, 1 - step / args.steps)
            opt.step()
            step += 1
            if step % args.eval_every == 0 or step == args.steps:
                score = evaluate(model, val)
                history.append((step, round(train_loss.item(), 4), round(score, 4)))
                saved = ""
                if score < best:
                    best, saved = score, "  (saved best)"
                    save_plain(model, args.ckpt)
                print(f"step {step:5d} | train loss {train_loss.item():.3f} | val loss {score:.4f} | {time.time() - start:5.0f}s{saved}", flush=True)
            if step >= args.steps:
                break
    return history


def main():
    """Train (or load) the model, then show what each piece of context is worth on unseen matches."""
    args = parse_args()
    torch.manual_seed(args.seed)
    device = T.pick_device(args.device)
    if not os.path.exists(os.path.join(TOK_DIR, "train.npy")):
        import tokenize_players
        tokenize_players.main()
    with open(os.path.join(TOK_DIR, "vocab.json")) as f:
        vocab = json.load(f)
    with open(os.path.join(TOK_DIR, "players.json")) as f:
        players = json.load(f)
    hands = hand_tokens(vocab, players).to(device)

    history = None
    if not args.skip_train:
        num_tokens = ((len(vocab) + 63) // 64) * 64
        cards = torch.from_numpy(load_cards())
        model = T.LLM(num_tokens, args.dim, args.heads, ROW_LEN - 1, 4 * args.dim, args.layers)
        model.embedding = CardEmbedding(num_tokens, args.dim, hands.cpu(), cards)
        model = model.to(device)
        print(f"Device: {device} | {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters | vocab {len(vocab):,}\n")
        history = train(model, args, hands, device)
    model = T.load_checkpoint(args.ckpt, device)

    print("\n=== Next-shot loss on matches since July 2025 (lower is better) ===")
    test = PointLoader("test", 2048, device)
    ids = {t: i for i, t in enumerate(vocab)}
    surfaces = torch.tensor([ids["<hard>"], ids["<clay>"], ids["<grass>"]], device=device)

    def hide_names(rows):
        rows[:, SERVER], rows[:, RECEIVER] = hands[rows[:, SERVER]], hands[rows[:, RECEIVER]]
        return rows

    def wrong_surface(rows):
        rows[:, 1] = surfaces[(rows[:, 1] - surfaces[0] + 1) % 3]
        return rows

    def wrong_side(rows):
        rows[:, 2] = ids["<deuce>"] + ids["<ad>"] - rows[:, 2]
        return rows

    losses = {}
    for name, change in (("told everything", None), ("names hidden", hide_names),
                         ("told the wrong surface", wrong_surface), ("told the wrong side", wrong_side)):
        losses[name] = evaluate(model, test, change)
        print(f"  {name:24s} {losses[name]:.4f}")

    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    if args.ckpt == CKPT:
        with open(RESULTS, "w") as f:
            json.dump({"args": vars(args) | {"ckpt": "checkpoints/player_transformer.pt"}, "test_loss": losses, "history": history}, f, indent=2)
        print(f"\nSaved results to {RESULTS} and the model to {args.ckpt}")


if __name__ == "__main__":
    main()
