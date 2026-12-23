"""Step 1 of the player-aware model: turn every point into one row of tokens that starts
with who is playing and where.

    <men> <grass> <deuce> player:Jannik Sinner player:Carlos Alcaraz <pt> 4 f27 f+3 m2 o1*
     tour  surface  side        server               receiver         then the shots, as before

The shots are tokenized exactly as in tokenize_tennis.py. The five context tokens in front let
the same transformer learn that, say, a wide serve on grass means something else on clay.

Players with fewer than MIN_MATCHES training matches become <righty> or <lefty>: there isn't
enough data to learn their habits. Those two tokens also stand for "any player" on the web page.

Inputs (in data/raw/, fetched by download_data.py): men's and women's Match Charting CSVs.
Outputs (in data/player_tokens/):
  train.npy, val.npy, test.npy   one row per point, uint16, padded with <pad>
                                 (train: before 2025, val: January-June 2025, test: July 2025 onward)
  train_won.npy                  for each training row, whether the server won the point
  vocab.json                     token strings, in id order
  players.json                   the players the model knows, with their training matches
"""
import json
import os
import numpy as np
import pandas as pd
from tokenize_tennis import split_shots, ROOT, DATA_DIR

OUT_DIR = os.path.join(ROOT, "data", "player_tokens")
PERIODS = ["to-2009", "2010s", "2020s"]
VAL_START, TEST_START = "20250101", "20250701"
MIN_COUNT = 10                 # shots seen fewer times than this in training become <unk>
MIN_MATCHES = 10               # players with fewer training matches than this become <righty> or <lefty>
ROW_LEN = 49                   # tokens per row: 6 of context and <pt>, then up to 43 shots

SPECIALS = ["<pad>", "<unk>", "<pt>", "<2nd>", "<men>", "<women>", "<hard>", "<clay>", "<grass>",
            "<deuce>", "<ad>", "<righty>", "<lefty>"]
CONTEXT = 6                    # how many tokens come before the first serve, including <pt>
TOURS = {"m": "<men>", "w": "<women>"}
SURFACES = {"Hard": "<hard>", "Clay": "<clay>", "Grass": "<grass>"}
GAME_POINTS = {"0": 0, "15": 1, "30": 2, "40": 3, "AD": 4}


def serving_side(score):
    """'<deuce>' or '<ad>', from the score: '30-15' is an odd number of points played, so ad side.
    Works for tiebreak scores such as '6-5' too."""
    a, b = score.split("-")
    if a in GAME_POINTS and b in GAME_POINTS:
        played = GAME_POINTS[a] + GAME_POINTS[b]
    else:
        played = int(a) + int(b)
    return "<ad>" if played % 2 else "<deuce>"


def load_points():
    """One table with every usable point of both tours: context columns plus its shot tokens."""
    tables = []
    for tour in TOURS:
        matches = pd.read_csv(os.path.join(DATA_DIR, f"charting-{tour}-matches.csv"), encoding="latin-1",
                              dtype=str, on_bad_lines="skip").drop_duplicates("match_id").set_index("match_id")
        points = pd.concat([pd.read_csv(os.path.join(DATA_DIR, f"charting-{tour}-points-{period}.csv"),
                                        usecols=["match_id", "Pt", "Pts", "Svr", "1st", "2nd", "PtWinner"],
                                        dtype=str, encoding="latin-1") for period in PERIODS])
        points = points.drop_duplicates(["match_id", "Pt"]).join(matches, on="match_id")
        points["tour"] = tour
        tables.append(points)
    points = pd.concat(tables, ignore_index=True)
    points["surface"] = points["Surface"].str.strip().map(SURFACES)
    points = points[points["surface"].notna() & points["Svr"].isin(["1", "2"]) & points["1st"].notna()].copy()

    first = points["Svr"] == "1"
    for role, one, two in (("server", "1", "2"), ("receiver", "2", "1")):
        points[role] = points[f"Player {one}"].where(first, points[f"Player {two}"]).str.strip()
        hand = points[f"Pl {one} hand"].where(first, points[f"Pl {two} hand"]).fillna("R").str.strip().str.upper()
        points[f"{role}_hand"] = np.where(hand == "L", "<lefty>", "<righty>")
    points["side"] = [serving_side(s) for s in points["Pts"]]
    points["server_won"] = points["Svr"] == points["PtWinner"]

    shots = []
    for one, two in zip(points["1st"], points["2nd"]):
        s = split_shots(one)
        if isinstance(two, str) and two.strip():
            s = s + ["<2nd>"] + split_shots(two)
        shots.append(s)
    points["shots"] = shots
    # Points that don't open with a serve were awarded or not recorded, so there is no rally to learn from.
    return points[[bool(s) and s[0].lstrip("c")[:1] in tuple("0456") for s in shots]]


def split_name(match_id):
    """Which split a match belongs to, from the date its id starts with."""
    return "train" if match_id[:8] < VAL_START else "val" if match_id[:8] < TEST_START else "test"


def build_rows(points, ids, known):
    """Turn points into a (number of points, ROW_LEN) array of token ids."""
    rows = np.zeros((len(points), ROW_LEN), dtype=np.uint16)
    unk = ids["<unk>"]
    name = lambda player, hand: ids["player:" + player] if player in known else ids[hand]
    columns = ["tour", "surface", "side", "server", "server_hand", "receiver", "receiver_hand", "shots"]
    for row, (tour, surface, side, sv, sv_hand, rc, rc_hand, shots) in zip(rows, points[columns].itertuples(index=False)):
        tokens = [ids[TOURS[tour]], ids[surface], ids[side], name(sv, sv_hand), name(rc, rc_hand), ids["<pt>"]]
        tokens += [ids.get(s, unk) for s in shots]
        row[:min(len(tokens), ROW_LEN)] = tokens[:ROW_LEN]
    return rows


def main():
    """Build the vocabulary from training points only, then write the three splits."""
    os.makedirs(OUT_DIR, exist_ok=True)
    points = load_points()
    points["split"] = points["match_id"].map({m: split_name(m) for m in points["match_id"].unique()})
    train = points[points["split"] == "train"]

    counts = pd.Series([s for shots in train["shots"] for s in shots if s != "<2nd>"]).value_counts()
    shots = counts[counts >= MIN_COUNT].index.tolist()

    people = pd.concat([train[["match_id", "tour", role, f"{role}_hand"]].set_axis(["match", "tour", "name", "hand"], axis=1)
                        for role in ("server", "receiver")]).drop_duplicates(["match", "name"])
    people = people.groupby("name").agg(tour=("tour", "first"), matches=("match", "size"),
                                        hand=("hand", lambda h: h.mode()[0]))
    people = people[people["matches"] >= MIN_MATCHES].sort_values("matches", ascending=False)

    vocab = SPECIALS + ["player:" + name for name in people.index] + shots
    ids = {token: i for i, token in enumerate(vocab)}
    with open(os.path.join(OUT_DIR, "vocab.json"), "w") as f:
        json.dump(vocab, f)
    with open(os.path.join(OUT_DIR, "players.json"), "w") as f:
        json.dump(people.reset_index().to_dict("records"), f)

    for name in ("train", "val", "test"):
        part = points[points["split"] == name]
        rows = build_rows(part, ids, set(people.index))
        np.save(os.path.join(OUT_DIR, f"{name}.npy"), rows)
        if name == "train":
            np.save(os.path.join(OUT_DIR, "train_won.npy"), part["server_won"].to_numpy(bool))
        played = rows[:, CONTEXT:]
        print(f"{name:5s}: {part['match_id'].nunique():6,} matches, {len(rows):9,} points, {(played > 0).sum():10,} shot tokens, "
              f"{(played == ids['<unk>']).sum() / (played > 0).sum():.2%} <unk>, "
              f"{part['server'].isin(people.index).mean():.0%} of servers known by name")
    print(f"\nVocab size: {len(vocab):,} ({len(SPECIALS)} special, {len(people)} players, {len(shots):,} shots)")


if __name__ == "__main__":
    main()
