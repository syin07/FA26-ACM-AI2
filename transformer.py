"""A decoder-only transformer built from scratch, following CMU 10-202 HW4 and HW5.

The big picture: a transformer is an autocomplete. It reads a sequence of
tokens (here: daily stock returns, or tennis shots) and outputs a probability
for every possible next token. Training nudges its numbers (weights) so the
true next token gets a higher probability.

Data flow for one batch:
  token ids -> Embedding (+ position) -> N x TransformerBlock -> rms_norm -> Linear
           -> "logits": one score per possible next token, at every position

As in the homeworks, no torch.nn layers are used: only Module, ModuleList,
Parameter and Buffer. PyTorch provides tensors, automatic gradients and the GPU.

Used by tennis_transformer.py.
"""
import math
import os
import time
import numpy as np
import torch
from torch.nn import Module, ModuleList, Parameter, Buffer


# ---------------- Layers (HW4/HW5 Part II) ----------------
# Each layer is a small, reusable function with learnable numbers inside.

class Linear(Module):
    """A matrix multiply, Y = X W^T. The basic building block: it mixes the
    numbers in each vector into new numbers. W is learned during training."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        # Random start, scaled by sqrt(2 / in_dim) so outputs neither explode nor vanish
        self.weight = Parameter(torch.randn(out_dim, in_dim) * math.sqrt(2 / in_dim))

    def forward(self, X):
        return X @ self.weight.T


class Embedding(Module):
    """A lookup table: row i is the learned vector ("profile") for token id i.
    Turns integer token ids into vectors the rest of the network can work with."""
    def __init__(self, num_tokens, dim):
        super().__init__()
        self.weight = Parameter(torch.randn(num_tokens, dim))

    def forward(self, Y):
        return self.weight[Y]          # pick one row per token id


def silu(x):
    """A smooth on/off switch, x * sigmoid(x). Without a nonlinearity like this,
    stacking layers would collapse into one big matrix multiply."""
    return x * torch.sigmoid(x)


def rms_norm(X, eps=1e-5):
    """Rescale each vector to an average size of 1, so numbers stay stable as
    they pass through many layers. eps avoids dividing by zero."""
    return X / torch.sqrt((X ** 2).mean(dim=-1, keepdim=True) + eps)


def self_attention(Q, K, V, mask=None):
    """The core idea of a transformer: softmax(Q K^T / sqrt(d) + M) V.

    Each position asks a question (Q, its query), compares it with every
    position's label (K, its key), turns those match scores into weights that
    sum to 1 (softmax), and takes a weighted average of their information (V).
    The mask M is -infinity for future positions, so a token can only look back.
    """
    d = Q.shape[-1]
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d)   # how relevant is each earlier token?
    if mask is not None:
        scores = scores + mask                        # block the future
    return torch.softmax(scores, dim=-1) @ V          # weighted mix of what they offer


class MultiHeadAttentionKVCache(Module):
    """Attention run several times in parallel ("heads"), each free to look for
    a different pattern (e.g. recent volatility vs. a long-ago crash).

    The KV cache stores past keys and values during generation, so producing
    each new token only processes that one token instead of the whole sequence.
    """
    def __init__(self, dim, n_heads, max_cache_size):
        super().__init__()
        self.n_heads = n_heads
        self.wq = Linear(dim, dim)     # makes the queries
        self.wk = Linear(dim, dim)     # makes the keys
        self.wv = Linear(dim, dim)     # makes the values
        self.wp = Linear(dim, dim)     # recombines the heads at the end
        self.k_cache = Buffer(torch.zeros(1, max_cache_size, dim))
        self.v_cache = Buffer(torch.zeros(1, max_cache_size, dim))

    def forward(self, X, mask=None, seq_pos=0, use_kv_cache=False):
        B, T, D = X.shape              # batch size, sequence length, vector size
        h = self.n_heads
        Q = self.wq(X)
        K = self.wk(X)
        V = self.wv(X)
        if use_kv_cache:
            # Save the new keys/values at their positions, then attend over everything so far
            self.k_cache[:, seq_pos:seq_pos + T] = K
            self.v_cache[:, seq_pos:seq_pos + T] = V
            K = self.k_cache[:, :seq_pos + T]
            V = self.v_cache[:, :seq_pos + T]
        # Split the vector into h heads: (B, T, D) -> (B, h, T, D/h)
        Q = Q.reshape(B, T, h, D // h).transpose(1, 2)
        K = K.reshape(B, K.shape[1], h, D // h).transpose(1, 2)
        V = V.reshape(B, V.shape[1], h, D // h).transpose(1, 2)
        Y = self_attention(Q, K, V, mask)
        Y = Y.transpose(1, 2).reshape(B, T, D)   # glue the heads back together
        return self.wp(Y)


class MLP(Module):
    """A small two-layer network applied to each position on its own:
    expand (w1), switch (silu), shrink back (w2). Attention gathers
    information from other tokens; the MLP processes what was gathered."""
    def __init__(self, dim, ffn_dim):
        super().__init__()
        self.w1 = Linear(dim, ffn_dim)
        self.w2 = Linear(ffn_dim, dim)

    def forward(self, X):
        return self.w2(silu(self.w1(X)))


class TransformerBlock(Module):
    """One layer of the transformer: attention, then the MLP.
        Z = X + Attention(norm(X))
        Y = Z + MLP(norm(Z))
    The "X +" (residual connection) means each block adds a correction on top
    of its input instead of replacing it, which keeps deep networks trainable."""
    def __init__(self, dim, n_heads, ffn_dim, max_cache_size):
        super().__init__()
        self.attn = MultiHeadAttentionKVCache(dim, n_heads, max_cache_size)
        self.mlp = MLP(dim, ffn_dim)

    def forward(self, X, mask=None, seq_pos=0, use_kv_cache=False):
        Z = X + self.attn(rms_norm(X), mask, seq_pos, use_kv_cache)
        return Z + self.mlp(rms_norm(Z))


class LLM(Module):
    """The whole model: token ids in, a score for every possible next token out.

    num_tokens  vocabulary size (how many different tokens exist)
    dim         length of each token's vector
    n_heads     attention heads per block
    max_seq_len longest sequence the model can read at once (its "context")
    ffn_dim     hidden size of each MLP (usually 4 x dim)
    num_layers  how many TransformerBlocks are stacked
    """
    def __init__(self, num_tokens, dim, n_heads, max_seq_len, ffn_dim, num_layers):
        super().__init__()
        # Kept so a saved checkpoint can rebuild the same architecture
        self.config = dict(num_tokens=num_tokens, dim=dim, n_heads=n_heads,
                           max_seq_len=max_seq_len, ffn_dim=ffn_dim, num_layers=num_layers)
        self.embedding = Embedding(num_tokens, dim)                    # what each token is
        self.pos_embeddings = Parameter(torch.randn(max_seq_len, dim))  # where it sits in the sequence
        self.layers = ModuleList(
            [TransformerBlock(dim, n_heads, ffn_dim, max_seq_len) for _ in range(num_layers)]
        )
        self.output = Linear(dim, num_tokens)                          # vector -> one score per token
        # Causal mask: -inf above the diagonal, so position i never sees positions after i
        self.mask = Buffer(torch.triu(torch.full((max_seq_len, max_seq_len), float("-inf")), diagonal=1))

    def forward(self, tokens, seq_pos=0, use_kv_cache=False):
        """tokens: (batch, T) integer ids. Returns logits: (batch, T, num_tokens).
        The logits at position t are the model's guess for token t+1."""
        T = tokens.shape[1]
        X = self.embedding(tokens) + self.pos_embeddings[seq_pos:seq_pos + T]
        mask = self.mask[seq_pos:seq_pos + T, :seq_pos + T]
        for layer in self.layers:
            X = layer(X, mask, seq_pos, use_kv_cache)
        return self.output(rms_norm(X))


# ---------------- Training pieces (HW5 Part III) ----------------

def cross_entropy_loss(logits, y, keep=None):
    """How surprised the model is by the true next tokens (lower is better):
        loss = average of  log(sum_j e^{z_j}) - z_true  =  -log p(true token)
    A model that guesses uniformly among V tokens scores ln(V).
    `keep` optionally selects which positions count (e.g. to skip separators)."""
    logits = logits.reshape(-1, logits.shape[-1])
    y = y.reshape(-1)
    losses = torch.logsumexp(logits, dim=1) - logits[torch.arange(logits.shape[0], device=logits.device), y]
    if keep is not None:
        losses = losses[keep.reshape(-1)]
    return losses.mean()


class DataLoader:
    """Feeds training batches straight from a token file on disk, as in HW5.

    Each batch is batch_size rows of seq_len+1 consecutive tokens. The input is
    every token but the last; the target is every token but the first, i.e. the
    same sequence shifted by one, so each position learns to predict the next.
    shuffle=True visits the batches in a new random order each pass.
    """
    def __init__(self, filename, seq_len, batch_size, device="cpu", shuffle=False, seed=0):
        self.filename = filename
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.device = device
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        # Each token is a 2-byte integer (uint16).
        # minus one so a batch never reads past the end of the file
        self.num_batches = os.path.getsize(filename) // (seq_len * batch_size * 2) - 1
        self.order = np.arange(self.num_batches)
        self.current_batch = 0

    def __iter__(self):
        """Start a new pass over the data (called by `for x, y in loader`)."""
        self.current_batch = 0
        if self.shuffle:
            self.rng.shuffle(self.order)
        return self

    def __next__(self):
        """Read the next batch from disk and return (inputs, targets)."""
        if self.current_batch >= self.num_batches:
            raise StopIteration
        n_tokens = (self.seq_len + 1) * self.batch_size
        with open(self.filename, "rb") as f:
            f.seek(int(self.order[self.current_batch]) * self.seq_len * self.batch_size * 2)
            data = f.read(n_tokens * 2)
        batch = torch.tensor(np.frombuffer(data, dtype=np.uint16).astype(np.int64))
        batch = batch.reshape(self.batch_size, self.seq_len + 1).to(self.device)
        self.current_batch += 1
        return batch[:, :-1], batch[:, 1:]


class Adam:
    """The optimizer: after each batch, nudge every weight to lower the loss.

    Plain gradient descent steps by -lr * gradient. Adam also keeps, per weight,
    a running average of the gradient (u, "momentum") and of its square (v, how
    noisy it is), and steps by -lr * u / sqrt(v). Noisy weights take smaller steps.
    """
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params = list(params)     # list(): model.parameters() can only be read once
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.t = 0
        self.u = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def step(self):
        """Apply one update to every weight, using the gradients from loss.backward()."""
        self.t += 1
        with torch.no_grad():          # the update itself should not be tracked for gradients
            for i, p in enumerate(self.params):
                if p.grad is None:
                    continue
                g = p.grad
                self.u[i] = self.beta1 * self.u[i] + (1 - self.beta1) * g
                self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * g * g
                u_hat = self.u[i] / (1 - self.beta1 ** self.t)   # correct the bias toward 0
                v_hat = self.v[i] / (1 - self.beta2 ** self.t)   # in the first few steps
                p -= self.lr * u_hat / (torch.sqrt(v_hat) + self.eps)

    def zero_grad(self):
        """Clear old gradients; PyTorch adds new ones on top otherwise."""
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()


def pick_device(name="auto"):
    """Choose where to run: an NVIDIA GPU (cuda), an Apple GPU (mps), or the CPU."""
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def evaluate(model, loader, ignore_tokens=(), max_batches=50):
    """Average loss on data the model is not trained on (no weight updates).
    Positions whose input or target is in ignore_tokens (e.g. separators) are skipped."""
    total, count = 0.0, 0
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            if i == max_batches:
                break
            keep = torch.ones_like(y, dtype=torch.bool)
            for t in ignore_tokens:
                keep &= (x != t) & (y != t)
            n = int(keep.sum())
            if n:
                total += cross_entropy_loss(model(x).float(), y, keep).item() * n
                count += n
    return total / count


def train(model, opt, train_loader, val_loader, steps, eval_every, ignore_tokens=(), ckpt_path=None):
    """HW5's training loop, repeated for `steps` batches:
        1. predict (model(x))  2. measure the loss  3. clear old gradients
        4. compute new gradients (loss.backward())  5. update weights (opt.step())
    Every eval_every steps it checks the validation loss and saves the model
    if it is the best so far (so stopping early still leaves a good checkpoint)."""
    best_val, step, start = float("inf"), 0, time.time()
    history = []
    while step < steps:
        for x, y in train_loader:
            loss = cross_entropy_loss(model(x).float(), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step % eval_every == 0 or step == steps:
                val = evaluate(model, val_loader, ignore_tokens)
                history.append((step, loss.item(), val))
                saved = ""
                if val < best_val:
                    best_val = val
                    if ckpt_path:
                        save_checkpoint(model, ckpt_path)
                        saved = "  (saved best)"
                print(f"step {step:5d} | train loss {loss.item():.3f} | val loss {val:.3f} | "
                      f"{time.time() - start:5.0f}s{saved}", flush=True)
            if step >= steps:
                break
    return history


def save_checkpoint(model, path):
    """Save the model's architecture and learned weights to a file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"config": model.config, "state_dict": model.state_dict()}, path)


def load_checkpoint(path, device="cpu"):
    """Rebuild a model from a saved checkpoint, ready to evaluate or generate."""
    ckpt = torch.load(path, map_location=device)
    model = LLM(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model


# ---------------- Generation ----------------

def generate(model, prompt_tokens, temp=1.0, max_tokens=100, stop_tokens=()):
    """Write new tokens one at a time, as in HW5: run the model, turn the last
    position's scores into probabilities, sample one token, feed it back in.
    temp < 1 plays it safe, temp > 1 is more adventurous. Uses the KV cache,
    so each step only processes the newest token. Returns the new tokens."""
    device = next(model.parameters()).device
    generated = []
    tokens = torch.tensor([prompt_tokens], device=device)
    seq_pos = 0
    with torch.no_grad():
        for _ in range(max_tokens):
            if seq_pos + tokens.shape[1] > model.config["max_seq_len"]:
                break
            logits = model(tokens, seq_pos=seq_pos, use_kv_cache=True)
            probs = torch.softmax(logits[0, -1].float() / temp, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).item()
            generated.append(next_token)
            if next_token in stop_tokens:
                break
            seq_pos += tokens.shape[1]
            tokens = torch.tensor([[next_token]], device=device)
    return generated


def sample_paths(model, context, n_steps, n_paths, temp=1.0, allowed=None):
    """Generate many possible futures at once from the same starting context:
    a Monte Carlo simulation where the model supplies the randomness.
    (No KV cache here: the cache holds only one sequence.)
    `allowed` optionally limits sampling to the first `allowed` token ids."""
    device = next(model.parameters()).device
    max_len = model.config["max_seq_len"]
    seqs = torch.tensor(context, device=device).repeat(n_paths, 1)
    with torch.no_grad():
        for _ in range(n_steps):
            logits = model(seqs[:, -max_len:])[:, -1].float()
            if allowed is not None:
                logits[:, allowed:] = float("-inf")
            next_tokens = torch.multinomial(torch.softmax(logits / temp, dim=-1), num_samples=1)
            seqs = torch.cat([seqs, next_tokens], dim=1)
    return seqs[:, len(context):].cpu().numpy()


# ---------------- Baselines ----------------

def baseline_losses(train_tokens, eval_tokens, vocab_size, ignore_tokens=()):
    """Two simple models the transformer has to beat, scored the same way as evaluate():
      unigram  always predicts how common each token was in training (ignores history)
      bigram   predicts from the previous token only (a lookup table of pairs)
    Beating the bigram means the transformer uses more than one step of context."""
    prev, nxt = eval_tokens[:-1].astype(np.int64), eval_tokens[1:].astype(np.int64)
    keep = np.ones(len(nxt), dtype=bool)
    for t in ignore_tokens:
        keep &= (prev != t) & (nxt != t)
    uni = np.bincount(train_tokens, minlength=vocab_size) + 1.0     # add-one smoothing
    uni = uni / uni.sum()
    counts = np.ones((vocab_size, vocab_size))
    np.add.at(counts, (train_tokens[:-1].astype(np.int64), train_tokens[1:].astype(np.int64)), 1)
    bi = counts / counts.sum(axis=1, keepdims=True)
    return -np.log(uni[nxt[keep]]).mean(), -np.log(bi[prev[keep], nxt[keep]]).mean()
