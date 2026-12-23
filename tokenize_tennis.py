"""Step 1 of the tennis pipeline: turn Match Charting Project shot codes into tokens.

Volunteers record every point as a code string (serve direction, then each
shot's type and direction, ending in a winner or error). We treat tennis as a
language: each shot is one "word" (token), each point a sentence, each match a
document, so the transformer can learn to predict the next shot.

Each shot is one token. A point's code such as "6f18f3d@" splits into
["6", "f18", "f3d@"]: the serve, then one token per shot, each starting with
its shot-type letter. Each point starts with <pt>; a second serve is marked
<2nd>; each match is one "document", ended by <sep>.

Inputs (in data/raw/, fetched by download_data.py): the men's Match Charting CSVs.
Outputs (in data/tokens/):
  train.bin, val.bin, test.bin   uint16 token streams (train: before 2022,
                                 val: 2022-2023, test: 2024 onward)
  vocab.json                     token strings, in id order
"""
import json
import os
import numpy as np
import pandas as pd
from transformer import baseline_losses

ROOT = os.path.dirname(os.path.abspath(__file__))   # paths are relative to this folder, so scripts run from anywhere
DATA_DIR = os.path.join(ROOT, "data", "raw")
OUT_DIR = os.path.join(ROOT, "data", "tokens")
POINT_FILES = ["charting-m-points-to-2009.csv", "charting-m-points-2010s.csv", "charting-m-points-2020s.csv"]
SPECIALS = ["<sep>", "<pt>", "<2nd>", "<unk>"]
SEP, PT, SECOND, UNK = range(4)
MIN_COUNT = 10                 # shots seen fewer times than this in training become <unk>
VAL_START, TEST_START = "20220101", "20240101"
SEED = 0

SHOT_LETTERS = set("fbrsvzopuylmhijktq")   # every new shot starts with one of these

# Readable names. The quick-start guide documents f b r s v o l m, the serve and
# direction digits, depths, errors, outcomes and + - =; the rest follow the
# MatchChart spreadsheet's Instructions tab.
SHOT_NAMES = {"f": "forehand", "b": "backhand", "r": "forehand slice", "s": "backhand slice",
              "v": "forehand volley", "z": "backhand volley", "o": "overhead", "p": "backhand overhead",
              "u": "forehand drop shot", "y": "backhand drop shot", "l": "forehand lob", "m": "backhand lob",
              "h": "forehand half-volley", "i": "backhand half-volley", "j": "forehand swinging volley",
              "k": "backhand swinging volley", "t": "trick shot", "q": "unknown shot"}
SERVES = {"4": "wide", "5": "body", "6": "down the T", "0": "unknown direction"}
DIRECTIONS = {"1": "to the forehand side", "2": "down the middle", "3": "to the backhand side", "0": ""}
DEPTHS = {"7": "shallow", "8": "deep", "9": "very deep"}
ERRORS = {"n": "into the net", "w": "wide", "d": "long", "x": "wide and long", "e": "", "g": "foot fault"}
OUTCOMES = {"*": "WINNER", "#": "forced error", "@": "unforced error"}
POSITIONS = {"+": "approaching", "-": "at the net", "=": "at the baseline"}


def split_shots(code):
    """Cut one point's code into shots: a new shot starts at every shot-type letter.
    '6f18f3d@' -> ['6', 'f18', 'f3d@']  (serve T, forehand return, forehand long unforced error)"""
    if not isinstance(code, str):
        return []
    code = code.replace(" ", "")
    shots, cur = [], ""
    for ch in code:
        if ch in SHOT_LETTERS and cur:
            shots.append(cur)
            cur = ""
        cur += ch
    if cur:
        shots.append(cur)
    return shots


def describe(token):
    """A readable version of one token, e.g. 'f18' -> 'forehand to the forehand side (deep)'."""
    if token.startswith("<"):
        return {"<pt>": "| new point |", "<2nd>": "(second serve)", "<sep>": "| end of match |"}.get(token, "?")
    lets = token.count("c") if token[0] in "c0456" else 0
    body = token.replace("c", "") if lets else token
    words, extras = [], []
    if body and body[0] in SERVES:
        words.append(f"serve {SERVES[body[0]]}")
        rest = body[1:]
    elif body and body[0] in SHOT_NAMES:
        words.append(SHOT_NAMES[body[0]])
        rest = body[1:]
    else:
        return f"[{token}]"
    for ch in rest:
        if ch in DIRECTIONS and DIRECTIONS[ch] and len(words) == 1:
            words.append(DIRECTIONS[ch])
        elif ch in DEPTHS:
            extras.append(DEPTHS[ch])
        elif ch in POSITIONS:
            extras.append(POSITIONS[ch])
        elif ch in ERRORS and ERRORS[ch]:
            extras.append(ERRORS[ch])
        elif ch in OUTCOMES:
            extras.append(OUTCOMES[ch])
    text = " ".join(words)
    if extras:
        text += f" ({', '.join(extras)})"
    return ("let, " * lets) + text


def point_shots(first, second):
    """All tokens for one point: <pt>, the first-serve shots, and, if the first
    serve was a fault, <2nd> followed by the second-serve shots."""
    shots = ["<pt>"] + split_shots(first)
    if isinstance(second, str) and second.strip():
        shots += ["<2nd>"] + split_shots(second)
    return shots


def load_matches():
    """Read every point file and return {match_id: list of token strings},
    with each match's points in order and <sep> at the end."""
    frames = [pd.read_csv(os.path.join(DATA_DIR, f), usecols=["match_id", "Pt", "1st", "2nd"],
                          dtype={"1st": str, "2nd": str}, encoding="latin-1") for f in POINT_FILES]
    points = pd.concat(frames).sort_values(["match_id", "Pt"])
    matches = {}
    for match_id, group in points.groupby("match_id", sort=False):
        shots = []
        for first, second in zip(group["1st"], group["2nd"]):
            shots += point_shots(first, second)
        matches[match_id] = shots + ["<sep>"]
    return matches


def main():
    """Split matches by date, build the vocabulary from training matches,
    write the three token files, and print the baselines to beat."""
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    matches = load_matches()
    split_of = lambda mid: "train" if mid[:8] < VAL_START else ("val" if mid[:8] < TEST_START else "test")
    splits = {"train": [], "val": [], "test": []}
    for mid, shots in matches.items():
        splits[split_of(mid)].append(shots)

    # Vocabulary from training matches only
    counts = pd.Series([s for m in splits["train"] for s in m if not s.startswith("<")]).value_counts()
    vocab = SPECIALS + counts[counts >= MIN_COUNT].index.tolist()
    ids = {tok: i for i, tok in enumerate(vocab)}
    with open(os.path.join(OUT_DIR, "vocab.json"), "w") as f:
        json.dump(vocab, f)

    tokens = {}
    for name, match_list in splits.items():
        order = rng.permutation(len(match_list))           # so batches mix different matches
        arr = np.array([ids.get(s, UNK) for i in order for s in match_list[i]], dtype=np.uint16)
        arr.tofile(os.path.join(OUT_DIR, f"{name}.bin"))
        tokens[name] = arr
        n_points = int((arr == PT).sum())
        print(f"{name:5s}: {len(match_list):5d} matches, {n_points:,} points, {len(arr):,} tokens, "
              f"{(arr == UNK).mean():.2%} <unk>")

    print(f"\nVocab size: {len(vocab)} (4 special tokens + {len(vocab) - 4} distinct shots seen >= {MIN_COUNT} times)")
    print("Most common shots:")
    for tok in vocab[4:12]:
        print(f"  {tok:6s} {counts[tok]:9,}  {describe(tok)}")
    uni, bi = baseline_losses(tokens["train"], tokens["val"], len(vocab), ignore_tokens=(SEP,))
    print("\nBaselines your transformer's validation loss should beat:")
    print(f"  unigram (how common each shot is): {uni:.3f}")
    print(f"  bigram (only the previous shot):   {bi:.3f}")


if __name__ == "__main__":
    main()
