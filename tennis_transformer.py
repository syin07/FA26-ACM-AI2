"""Steps 2-6 of the tennis pipeline: an end-to-end transformer on tennis rallies
(Match Charting Project, men's matches).

The idea: tennis as a language. Each shot is a word and each point a sentence,
so a language model trained on ~830K real points learns which shots tend to
follow which, and can then predict, score and even invent rallies.

Pipeline, as in HW5: tokens -> train -> evaluate -> use the model.
  1. Tokenize: each shot becomes a token, each match a document (tokenize_tennis.py)
  2. Train the from-scratch transformer (transformer.py) to predict the next shot
  3. Evaluate on 2024 onward against unigram/bigram baselines
  4. Calibration: does the model's predicted ace / first-serve-fault rate match reality?
  5. Peek inside: the model's top predictions after a few rally openings
  6. Generate brand-new points and print them in plain English

Run:  python tennis_transformer.py               (train + evaluate)
      python tennis_transformer.py --skip-train  (reuse the saved checkpoint)
"""
import argparse
import json
import os
import numpy as np
import torch
import transformer as T
from tokenize_tennis import describe, SEP, PT, SECOND, ROOT, OUT_DIR as TOK_DIR

CKPT = os.path.join(ROOT, "checkpoints", "tennis_transformer.pt")
RESULTS = os.path.join(ROOT, "results", "tennis_results.json")


def parse_args():
    """Command-line options, e.g. `--steps 5000` or `--dim 256`; run with -h to list them."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=2000, help="training steps (batches)")
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=256, help="shots of context (~40 points)")
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="auto", help="auto, cpu, mps (Apple GPU) or cuda")
    p.add_argument("--skip-train", action="store_true", help="load the checkpoint instead of training")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def ensure_tokens():
    """Create the token files first if they don't exist yet (step 1)."""
    if not os.path.exists(os.path.join(TOK_DIR, "train.bin")):
        print("Token files not found, running tokenize_tennis.py first...\n")
        import tokenize_tennis
        tokenize_tennis.main()
        print()


def serve_token_ids(vocab):
    """Ids of first-serve tokens that are aces (serve + '*') or faults (serve + an error letter)."""
    is_serve = lambda t: t.lstrip("c")[:1] in "0456" and not t.startswith("<")
    aces = [i for i, t in enumerate(vocab) if is_serve(t) and "*" in t]
    faults = [i for i, t in enumerate(vocab) if is_serve(t) and any(e in t for e in "nwdxg")]
    return aces, faults


def calibration(model, loader, vocab, max_batches=50):
    """At every '<pt>' the model predicts the first serve. Compare its average
    P(ace) and P(fault) with how often those actually happened."""
    aces, faults = serve_token_ids(vocab)
    pred = {"ace": [], "fault": []}
    actual = {"ace": [], "fault": []}
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            if i == max_batches:
                break
            at_pt = x == PT
            probs = torch.softmax(model(x).float(), dim=-1)[at_pt]      # (n_points, vocab)
            nxt = y[at_pt]
            for name, ids in (("ace", aces), ("fault", faults)):
                ids_t = torch.tensor(ids, device=x.device)
                pred[name].append(probs[:, ids_t].sum(-1).cpu())
                actual[name].append(torch.isin(nxt, ids_t).float().cpu())
    return {k: (float(torch.cat(pred[k]).mean()), float(torch.cat(actual[k]).mean())) for k in pred}


def top_next(model, vocab, prompt, k=5):
    """Feed the model a rally opening (a list of shot tokens) and return its k
    most likely next shots with their probabilities."""
    ids = {t: i for i, t in enumerate(vocab)}
    x = torch.tensor([[ids[t] for t in prompt]], device=next(model.parameters()).device)
    with torch.no_grad():
        probs = torch.softmax(model(x)[0, -1].float(), dim=-1)[:len(vocab)]
    p, idx = probs.topk(k)
    return [(vocab[i], float(pi)) for pi, i in zip(p.cpu(), idx.cpu())]


def main():
    """Run the whole pipeline: load tokens, train (or load) the model, then evaluate and use it."""
    args = parse_args()
    torch.manual_seed(args.seed)
    device = T.pick_device(args.device)
    ensure_tokens()

    with open(os.path.join(TOK_DIR, "vocab.json")) as f:
        vocab = json.load(f)
    tokens = {s: np.fromfile(os.path.join(TOK_DIR, f"{s}.bin"), dtype=np.uint16) for s in ("train", "val", "test")}
    print(f"Device: {device} | vocab {len(vocab)} | train {len(tokens['train']):,} tokens | "
          f"val {len(tokens['val']):,} | test {len(tokens['test']):,}")

    loader = lambda split, shuffle: T.DataLoader(os.path.join(TOK_DIR, f"{split}.bin"), args.seq_len,
                                                 args.batch_size, device, shuffle=shuffle, seed=args.seed)
    # Step 2: build a fresh model and train it (or load the one saved last time)
    if args.skip_train:
        model = T.load_checkpoint(CKPT, device)
    else:
        num_tokens = ((len(vocab) + 63) // 64) * 64                  # round up: slightly faster matmuls
        model = T.LLM(num_tokens, args.dim, args.heads, args.seq_len, 4 * args.dim, args.layers).to(device)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"Model: {args.layers} layers, dim {args.dim}, {args.heads} heads, {n_params:.2f}M parameters\n")
        opt = T.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.95))
        T.train(model, opt, loader("train", True), loader("val", False), args.steps,
                args.eval_every, ignore_tokens=(SEP,), ckpt_path=CKPT)
        model = T.load_checkpoint(CKPT, device)                      # best validation checkpoint

    # Step 3: score it on matches it never saw, next to the simple baselines
    print("\n=== Next-shot prediction on matches from 2024 onward ===")
    test_loss = T.evaluate(model, loader("test", False), ignore_tokens=(SEP,), max_batches=10**9)
    uni, bi = T.baseline_losses(tokens["train"], tokens["test"], len(vocab), ignore_tokens=(SEP,))
    print(f"  unigram baseline   {uni:.3f}")
    print(f"  bigram baseline    {bi:.3f}")
    print(f"  transformer        {test_loss:.3f}   (lower is better)")

    # Step 4: when it says "8% chance of an ace", do aces really happen ~8% of the time?
    print("\n=== Calibration on test points: predicted vs actual first-serve outcomes ===")
    calib = calibration(model, loader("test", False), vocab)
    for name, (p, a) in calib.items():
        print(f"  first-serve {name:5s}  model says {p:.1%} | actually {a:.1%}")

    # Step 5: peek at its predictions after a few rally openings
    print("\n=== What does the model expect next? (top 5) ===")
    peeks = {}
    for prompt in (["<pt>"], ["<pt>", "6"], ["<pt>", "4", "f18"], ["<pt>", "5", "b28", "f1"]):
        shown = " -> ".join(describe(t) for t in prompt[1:]) or "start of a point"
        print(f"  After: {shown}")
        peeks[" ".join(prompt)] = top_next(model, vocab, prompt)
        for tok, p in peeks[" ".join(prompt)]:
            print(f"      {p:6.1%}  {describe(tok)}")

    # Step 6: let it write whole points from scratch, shot by shot
    print("\n=== Five brand-new points written by the model ===")
    samples = []
    for i in range(5):
        new = T.generate(model, [PT], temp=1.0, max_tokens=40, stop_tokens=(PT, SEP))
        shots = [vocab[t] for t in new if t not in (PT, SEP)]
        samples.append(shots)
        print(f"  {i + 1}. " + " -> ".join(describe(s) for s in shots))

    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    with open(RESULTS, "w") as f:
        json.dump({"args": vars(args), "test_loss": test_loss, "unigram": uni, "bigram": bi,
                   "first_serve_calibration": calib, "top_next": peeks, "samples": samples}, f, indent=2)
    print(f"\nSaved results to {RESULTS} and the model to {CKPT}")


if __name__ == "__main__":
    main()
