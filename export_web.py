"""Copy the trained player-aware model into web/, so the rally builder can run it in the browser.

Reads   checkpoints/player_transformer.pt and data/player_tokens/
Writes  web/model/weights.bin   every weight as float32, one tensor after another
        web/model/model.json    model size, vocabulary, players, and where each tensor starts
        web/model/checks.json   PyTorch's own answers, which web/tests.html compares against

Run this again after every retraining:  python export_web.py
"""
import json
import os
import torch
import transformer as T
from player_transformer import CKPT
from tokenize_tennis import ROOT
from tokenize_players import OUT_DIR as TOK_DIR

WEB_MODEL = os.path.join(ROOT, "web", "model")

# Points the browser version must score the same way PyTorch does.
FINAL = ["<men>", "<grass>", "<deuce>", "player:Jannik Sinner", "player:Carlos Alcaraz", "<pt>"]
CHECK_PROMPTS = [
    ["<men>", "<hard>", "<deuce>", "<righty>", "<righty>", "<pt>"],
    FINAL + ["4", "f27", "f+3", "m2"],
    ["<women>", "<clay>", "<ad>", "player:Iga Swiatek", "<lefty>", "<pt>", "4x", "<2nd>", "4", "f27", "b1", "r3"],
    FINAL + ["6", "f28"] + ["f2", "f1", "b3", "b2"] * 6,
]


def main():
    """Write the three files in web/model/."""
    os.makedirs(WEB_MODEL, exist_ok=True)
    model = T.load_checkpoint(CKPT, "cpu")
    with open(os.path.join(TOK_DIR, "vocab.json")) as f:
        vocab = json.load(f)
    with open(os.path.join(TOK_DIR, "players.json")) as f:
        players = json.load(f)

    # The mask and the KV caches are buffers, not learned, so only parameters are saved.
    tensors, offset = [], 0
    with open(os.path.join(WEB_MODEL, "weights.bin"), "wb") as f:
        for name, p in model.named_parameters():
            values = p.detach().numpy().astype("<f4")
            f.write(values.tobytes())
            tensors.append({"name": name, "shape": list(values.shape), "offset": offset})
            offset += values.size

    with open(os.path.join(WEB_MODEL, "model.json"), "w") as f:
        json.dump({"config": model.config, "vocab": vocab, "players": players, "tensors": tensors}, f, separators=(",", ":"))

    ids = {tok: i for i, tok in enumerate(vocab)}
    checks = []
    with torch.no_grad():
        for prompt in CHECK_PROMPTS:
            logits = model(torch.tensor([[ids[t] for t in prompt]]))[0, -1, :len(vocab)]
            checks.append({"prompt": prompt, "logits": [round(float(z), 5) for z in logits]})
    with open(os.path.join(WEB_MODEL, "checks.json"), "w") as f:
        json.dump(checks, f, separators=(",", ":"))

    size = os.path.getsize(os.path.join(WEB_MODEL, "weights.bin")) / 1e6
    print(f"Exported {offset:,} weights ({size:.1f} MB), {len(vocab):,} tokens and {len(players)} players to {WEB_MODEL}")


if __name__ == "__main__":
    main()
