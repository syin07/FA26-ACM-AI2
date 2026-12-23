"""Player cards: describe every known player with 26 numbers, measured on their training matches.

A name alone is hard to learn from: most players have only a few thousand training points, and the
model ends up memorizing them instead of learning anything that carries over to their next match.
A card says the same thing in a form all players share ("lands 35% of serves wide", "wins 42% of
points on return"), so whatever the model learns about big servers applies to every big server.

Two steps keep the numbers honest:
  shrinking     a rate from few points is mostly luck, so each one is mixed with some points at the
                tour's average rate. The fewer points a player has, the closer they stay to average.
  standardizing 0 is the tour's average player, +1 is one standard deviation above it.

Input:  data/player_tokens/train.npy and train_won.npy (from tokenize_players.py)
Output: data/player_tokens/cards.npy, one row per vocabulary entry; all zeros unless it's a player

Run:  python player_cards.py        (player_transformer.py also does it when the file is missing)
"""
import json
import os
import numpy as np
from tokenize_players import OUT_DIR, CONTEXT

SHRINK_POINTS, SHRINK_STROKES = 200, 600      # how much average play is mixed into each rate
SERVER, RECEIVER = 3, 4                       # the columns of a row that hold the two players


def shot_flags(vocab):
    """For each question about a shot, a True/False answer for every token in the vocabulary."""
    shots = [t.lstrip("c") if t[0] != "<" and not t.startswith("player:") else "" for t in vocab]
    ask = lambda test: np.array([bool(s) and test(s) for s in shots])
    has = lambda marks: ask(lambda s: any(m in s for m in marks))
    serve, missed = ask(lambda s: s[0] in "0456"), ask(lambda s: any(m in s[1:] for m in "nwdxeg"))
    stroke = ask(lambda s: s[0] in "fbrsvzopuylmhijktq")
    flags = {
        "serve": serve, "stroke": stroke,
        "wide": ask(lambda s: s[0] == "4"), "down the T": ask(lambda s: s[0] == "6"),
        "ace": serve & has("*#"), "fault": serve & missed & ~has("*#@"),
        "winner": stroke & has("*") & ~missed, "unforced": stroke & has("@"), "forced": stroke & has("#"),
        "forehand": stroke & ask(lambda s: s[0] in "frvouhjt"), "slice": stroke & ask(lambda s: s[0] in "rs"),
        "at net": stroke & ask(lambda s: s[0] in "vzopuyhijk"),
    }
    for d in "123":
        flags["direction " + d] = stroke & ask(lambda s: d in s[1:])
    return flags


def build_cards(rows, won, vocab):
    """Returns (cards, names): cards has one row per token and one column per trait."""
    ids = {t: i for i, t in enumerate(vocab)}
    flags = shot_flags(vocab)
    size, known = len(vocab), np.array([t.startswith("player:") for t in vocab])
    server, receiver = rows[:, SERVER].astype(int), rows[:, RECEIVER].astype(int)
    first, shots = rows[:, CONTEXT].astype(int), rows[:, CONTEXT:].astype(int)
    everyone = np.ones(len(rows))
    men = rows[:, 0] == ids["<men>"]
    count = lambda who, x: np.bincount(who, x, size)          # add up x over each player's points
    on_mens_tour = count(server, men) + count(receiver, men) > (count(server, everyone) + count(receiver, everyone)) / 2

    names, columns = [], []

    def add(name, hits, tries, shrink):
        """One trait: hits out of tries for every player, pulled toward the average of their tour."""
        rate = np.zeros(size)
        for tour in (on_mens_tour & known, ~on_mens_tour & known):
            average = hits[tour].sum() / tries[tour].sum()
            rate[tour] = (hits[tour] + shrink * average) / (tries[tour] + shrink)
            rate[tour] = (rate[tour] - rate[tour].mean()) / rate[tour].std()
        names.append(name)
        columns.append(rate)

    # Serving and returning: counted once per point
    def per_point(name, who, hits, tries=everyone):
        add(name, count(who, hits * tries), count(who, tries * 1.0), SHRINK_POINTS)

    second = (shots == ids["<2nd>"]).any(axis=1)
    served_in = (flags["serve"][shots] & ~flags["fault"][shots]).any(axis=1)
    for side in ("<deuce>", "<ad>"):
        for aim in ("wide", "down the T"):
            per_point(f"serves {aim}, {side[1:-1]} side", server, flags[aim][first], rows[:, 2] == ids[side])
    per_point("aces and unreturned first serves", server, flags["ace"][first])
    per_point("first-serve faults", server, flags["fault"][first])
    per_point("double faults", server, ~served_in, second)
    per_point("points won on first serve", server, won, ~second)
    per_point("points won on second serve", server, won, second)
    per_point("return points won", receiver, ~won)
    per_point("aced or couldn't return", receiver, flags["ace"][shots].any(axis=1))
    for surface in ("<hard>", "<clay>", "<grass>"):
        here = rows[:, 1] == ids[surface]
        per_point(f"service points won on {surface[1:-1]}", server, won, here)
        per_point(f"return points won on {surface[1:-1]}", receiver, ~won, here)

    # Rally shots: the receiver hits strokes 1, 3, 5... after the serve, the server 2, 4, 6...
    stroke = flags["stroke"][shots]
    by_receiver = stroke & (np.cumsum(stroke, axis=1) % 2 == 1)
    by_server = stroke & ~by_receiver
    both = lambda kind: count(server, (kind & by_server).sum(axis=1)) + count(receiver, (kind & by_receiver).sum(axis=1))
    hit = both(stroke)
    for kind in ("winner", "unforced", "forced", "forehand", "slice", "at net", "direction 1", "direction 2", "direction 3"):
        add(f"strokes: {kind}", both(flags[kind][shots]), hit, SHRINK_STROKES)

    return np.clip(np.stack(columns, axis=1), -4, 4).astype(np.float32), names


def main():
    """Measure every player's card and show a few, to check they look right."""
    with open(os.path.join(OUT_DIR, "vocab.json")) as f:
        vocab = json.load(f)
    rows, won = np.load(os.path.join(OUT_DIR, "train.npy")), np.load(os.path.join(OUT_DIR, "train_won.npy"))
    cards, names = build_cards(rows, won, vocab)
    np.save(os.path.join(OUT_DIR, "cards.npy"), cards)
    print(f"{int(cards.any(axis=1).sum())} player cards with {len(names)} traits each. The most unusual thing about some of them:")
    for player in ("Jannik Sinner", "Carlos Alcaraz", "John Isner", "Iga Swiatek"):
        if "player:" + player in vocab:
            card = cards[vocab.index("player:" + player)]
            top = np.argsort(-np.abs(card))[:3]
            print(f"  {player}: " + ", ".join(f"{names[i]} {card[i]:+.1f}" for i in top))


if __name__ == "__main__":
    main()
