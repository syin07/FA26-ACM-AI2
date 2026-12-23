"""A 2-minute live demo of the whole pipeline, using the already-trained model.

  1. The data:        one real point from a match the model never saw
  2. The tokenizer:   that point's code -> shot tokens -> token ids
  3. The model:       its size, and its scores against the baselines
  4. Live prediction: the model guesses each shot of the real rally, one at a time
  5. Generation:      the model writes brand-new points

It never trains, so it runs in seconds. Sampling is seeded, so every run prints
the same output (safe to rehearse).

Run:  python demo.py            (prints everything)
      python demo.py --pause    (waits for Enter between sections, for presenting)
"""
import argparse
import json
import os
import sys
import numpy as np
import pandas as pd
import torch
import transformer as T
from tokenize_tennis import ROOT, DATA_DIR, OUT_DIR as TOK_DIR, PT, SEP, UNK, split_shots, describe

CKPT = os.path.join(ROOT, "checkpoints", "tennis_transformer.pt")
RESULTS = os.path.join(ROOT, "results", "tennis_results.json")
DEMO_MATCH = "20250713-M-Wimbledon-F-Carlos_Alcaraz-Jannik_Sinner"   # test year: never seen in training


def parse_args():
    """Command-line options; run with -h to list them."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pause", action="store_true", help="wait for Enter between sections")
    p.add_argument("--match", default=DEMO_MATCH, help="match_id to take the demo point from")
    p.add_argument("--seed", type=int, default=0, help="change to get different generated points")
    p.add_argument("--device", default="cpu", help="cpu is the most reliable for a live demo")
    return p.parse_args()


def preflight():
    """Stop early, with the fix, if any file the demo needs is missing."""
    needs = [(os.path.join(DATA_DIR, "charting-m-points-2020s.csv"), "python download_data.py"),
             (os.path.join(TOK_DIR, "vocab.json"), "python tokenize_tennis.py"),
             (CKPT, "python tennis_transformer.py   (trains the model, ~10 min)")]
    missing = [(path, fix) for path, fix in needs if not os.path.exists(path)]
    for path, fix in missing:
        print(f"Missing {os.path.relpath(path, ROOT)}  ->  run: {fix}")
    if missing:
        sys.exit(1)


def section(title, pause):
    """Print a section header; with --pause, wait for Enter first."""
    if pause:
        input("\n[press Enter] ")
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def pick_point(match_id):
    """A real rally from the demo match: 5-9 shots, first serve in, ending in a winner."""
    points = pd.read_csv(os.path.join(DATA_DIR, "charting-m-points-2020s.csv"),
                         usecols=["match_id", "Pt", "Pts", "1st", "2nd"], dtype=str, encoding="latin-1")
    points = points[points["match_id"] == match_id]
    if points.empty:
        sys.exit(f"Match {match_id} not found in charting-m-points-2020s.csv")
    for _, row in points.iterrows():
        shots = split_shots(row["1st"])
        if pd.isna(row["2nd"]) and 5 <= len(shots) <= 9 and shots[-1].endswith("*"):
            return row, shots
    sys.exit("No suitable rally found in that match; try another --match")


def main():
    """Walk through the pipeline from raw data to generated points."""
    args = parse_args()
    preflight()
    torch.manual_seed(args.seed)
    with open(os.path.join(TOK_DIR, "vocab.json")) as f:
        vocab = json.load(f)
    ids = {tok: i for i, tok in enumerate(vocab)}

    # 1. The data
    section("1. THE DATA: Match Charting Project, shot-by-shot records of pro tennis", args.pause)
    tokens = {s: np.fromfile(os.path.join(TOK_DIR, f"{s}.bin"), dtype=np.uint16) for s in ("train", "val", "test")}
    for name, years in (("train", "before 2022"), ("val", "2022-2023"), ("test", "2024 onward")):
        t = tokens[name]
        print(f"  {name:5s} ({years:11s}): {int((t == SEP).sum()):5,} matches, "
              f"{int((t == PT).sum()):8,} points, {len(t):10,} shot tokens")
    row, shots = pick_point(args.match)
    players = args.match.split("-F-")[-1].replace("_", " ").replace("-", " vs ")
    print(f"\n  Demo point: {players}, 2025 Wimbledon final (a test match: never seen in training)")
    print(f"  Point #{row['Pt']}, score {row['Pts']}")
    print(f"  Raw code from the dataset:  {row['1st']}")

    # 2. The tokenizer
    section("2. THE TOKENIZER: one token per shot (tokenize_tennis.py)", args.pause)
    print(f"  {row['1st']}  ->  {shots}\n")
    for s in shots:
        print(f"  {s:8s} id {ids.get(s, UNK):5d}   {describe(s)}")
    print(f"\n  Vocabulary: {len(vocab):,} tokens (4 special + {len(vocab) - 4:,} distinct shots)")

    # 3. The model
    section("3. THE MODEL: decoder-only transformer, built from scratch (transformer.py)", args.pause)
    model = T.load_checkpoint(CKPT, args.device)
    model.eval()
    cfg = model.config
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  {cfg['num_layers']} transformer blocks, {cfg['n_heads']} attention heads, "
          f"{cfg['dim']}-number vectors, {cfg['max_seq_len']}-shot memory, {n_params:.2f}M parameters")
    if os.path.exists(RESULTS):
        with open(RESULTS) as f:
            res = json.load(f)
        print(f"\n  Test loss on 2024+ matches (lower is better; from the last full run):")
        print(f"    unigram baseline  {res['unigram']:.3f}   ~{np.exp(-res['unigram']):.1%} on the true next shot")
        print(f"    bigram baseline   {res['bigram']:.3f}   ~{np.exp(-res['bigram']):.1%}")
        print(f"    transformer       {res['test_loss']:.3f}   ~{np.exp(-res['test_loss']):.1%}")

    # 4. Live prediction on the real rally
    section("4. LIVE: the model predicts each shot of the real Wimbledon rally", args.pause)
    prompt = [PT]
    for i, actual in enumerate(shots):
        with torch.no_grad():
            logits = model(torch.tensor([prompt], device=args.device))[0, -1, :len(vocab)].float()
        probs = torch.softmax(logits, dim=-1)
        actual_id = ids.get(actual, UNK)
        rank = int((probs > probs[actual_id]).sum()) + 1
        top = probs.topk(3)
        guesses = ", ".join(f"{describe(vocab[j])} {p:.0%}" for p, j in zip(top.values.tolist(), top.indices.tolist()))
        print(f"\n  Shot {i + 1}. Model's top guesses: {guesses}")
        print(f"          Actually: {describe(actual)}  "
              f"(model gave it {probs[actual_id]:.1%}, its #{rank} guess of {len(vocab):,})")
        prompt.append(actual_id)

    # 5. Generation
    section("5. GENERATION: three brand-new points written by the model", args.pause)
    shown = 0
    for _ in range(30):
        new = [vocab[t] for t in T.generate(model, [PT], temp=1.0, max_tokens=40, stop_tokens=(PT, SEP))
               if t not in (PT, SEP)]
        # Skip the occasional malformed sample: a point must start with a serve and end with an outcome
        if not new or not describe(new[0]).startswith("serve") or not any(c in new[-1] for c in "*#@nwdx"):
            continue
        shown += 1
        print(f"  {shown}. " + " -> ".join(describe(s) for s in new))
        if shown == 3:
            break
    print()


if __name__ == "__main__":
    main()
