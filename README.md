# Tennis as a language: a from-scratch transformer that predicts the next shot

A decoder-only transformer, built from scratch in the style of CMU 10-202 HW4/HW5
(no `torch.nn` layers), trained on shot-by-shot records of professional men's tennis.

Each **shot is a token**, each **point a sentence**, and each **match a document**.
The model learns which shots tend to follow which, then predicts, scores and even
writes new rallies.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_data.py          # ~200 MB of match data into data/raw/
python tennis_transformer.py     # tokenizes, trains (~10 min on an M-series Mac), evaluates
```

Afterwards, `python tennis_transformer.py --skip-train` reuses the saved model and only re-runs the evaluation.

## Pipeline

| Step | File | What it does |
|---|---|---|
| 0 | `download_data.py` | Downloads the Match Charting Project CSVs into `data/raw/` |
| 1 | `tokenize_tennis.py` | Splits each point's code into shot tokens (`"6f18f3d@"` → `6`, `f18`, `f3d@`), builds a 1,863-token vocabulary, writes `data/tokens/` |
| 2 | `tennis_transformer.py` | Trains the model to predict the next shot |
| 3 | 〃 | Scores it on 2024+ matches against unigram/bigram baselines |
| 4 | 〃 | Calibration: predicted vs. actual ace and first-serve-fault rates |
| 5 | 〃 | Shows the model's top predictions after a few rally openings |
| 6 | 〃 | Generates brand-new points and prints them in plain English |
| – | `transformer.py` | The model and training pieces: attention, KV cache, Adam, DataLoader, loss |

Matches are split by date: training before 2022, validation 2022–2023, test 2024 onward.

## Rally builder (interactive web page)

Pick two players, a surface and a serving side, then build a point shot by shot on a court.
The transformer shows where the next shot is likely to go and each player's chance of winning.
Click any earlier shot to ask "what if?", or change a player or the surface mid-rally.

```bash
cd web
python3 -m http.server 8000      # then open http://localhost:8000
```

There's nothing to install: the page uses React and runs the model in the browser, in plain
JavaScript. The trained model is included in `web/model/` (6 MB), so you don't need to train
anything first.

| File | What it does |
|---|---|
| `web/transformer.js` | The same model as `transformer.py`, prediction only |
| `web/shots.js` | What each shot code means, and the rules of a point |
| `web/simulate.js` | Next-shot probabilities, and win chances from 1,000 simulated rallies |
| `web/worker.js` | Runs the model in the background so the page stays responsive |
| `web/court.js`, `web/app.js`, `web/styles.css` | The court and the rest of the page |
| `web/search.js` | Finds players by name for the search bar |
| `web/avatars.js`, `web/faces.js`, `web/faces/` | The players' heads, cut out of photos |
| `web/credits.html` | Who took each photo, and its license |
| `web/story.js` | "How it learned tennis": the text, and turning scroll position into a moment in the story |
| `web/scene.js` | The 3D racket and ball for each moment, drawn with three.js |
| `web/texture.js` | Draws the clay, hard and grass surfaces (no image files) |
| `web/DESIGN.md` | Why the page looks the way it does |

## The player-aware model

The rally builder uses a second model, trained on men's and women's matches. Every point starts
with five extra tokens that say who is playing and where:

```
<men> <grass> <deuce> player:Jannik Sinner player:Carlos Alcaraz <pt> 4 f27 f+3 m2 o1*
```

It's the same transformer (`transformer.py`). What changed is the data, and how it learns about players.
Learning each name separately didn't work: the model memorized its training matches and carried little
over to new ones. Instead, every player gets a **card** of 26 habits measured on their training matches
(serve direction, faults, points won on return, winners, net play...), and the model learns what the
habits mean. What it learns about one big server then applies to all of them.

To retrain it:

```bash
python download_data.py --refresh    # latest matches (~200 MB on disk, ~30 MB to download)
python player_transformer.py         # tokenizes, trains (about 12 minutes on an M4 MacBook Air), evaluates
python export_web.py                 # copies the new model into web/model/
```

Then open `http://localhost:8000/tests.html` to check that the browser still agrees with PyTorch.
If you change the page's own code and don't see it, reload with Cmd+Shift+R to skip the browser's cache.

| File | What it does |
|---|---|
| `tokenize_players.py` | One row per point: tour, surface, side, server, receiver, then the shots |
| `player_cards.py` | Measures the 26 habits of every known player, using training matches only |
| `player_transformer.py` | Trains the model and measures what each piece of context is worth |
| `export_web.py` | Copies the trained model into `web/model/` |
| `cut_faces.py`, `face_masks.swift` | Cut the players' heads out of a folder of photos (Mac only; needs Pillow) |

Training uses matches before 2025, validation January to June 2025, and testing July 2025 onward.
The model knows 404 players by name (those with at least 10 training matches). Everyone else is
treated as an average right- or left-hander.
If you download newer data, run `tokenize_players.py` and `player_cards.py` again before training.

### Results on matches since July 2025

Next-shot loss is cross-entropy, so lower is better. The comparison with the original model uses
the same 100,297 shots from 120 men's matches.

| | Original model | Player-aware model |
|---|---|---|
| Next-shot loss, seeing only the current point | 3.280 | **3.043** |
| Next-shot loss, original also sees earlier points of the match | 3.041 | 3.043 |
| Average error in win chance, 72 common men's openings | 2.6 points | **2.1 points** |
| Largest error among them | 11.2 points | **8.5 points** |
| Picks the better of two shots, when real results clearly favor one | 108 of 121 | **116 of 121** |

The original model reads up to 256 tokens, so it can pick up a match's habits as it goes. The
player-aware model reads one point at a time and is told who is playing instead. The rally builder
only ever shows one point, so the first row is the one that matters there.

What each piece of context is worth (men and women, all test points):

| The model is told | Loss |
|---|---|
| Everything | **2.863** |
| Everything, but average players instead of names | 2.871 |
| The wrong surface | 2.888 |
| The wrong serving side | 3.482 |

**Telling players apart.** Correlation between predicted and real rates, across the players with at
least 700 test points (1 would be perfect, 0 means no idea):

| | Men, by name | Men, with cards | Women, by name | Women, with cards |
|---|---|---|---|---|
| Aces and unreturned serves | 0.61 | **0.72** | 0.57 | **0.76** |
| Faults | -0.05 | **0.64** | 0.41 | **0.78** |
| Serves out wide | 0.40 | **0.57** | 0.21 | **0.56** |
| Service points won | 0.34 | **0.60** | 0.41 | **0.66** |
| Return points won | 0.56 | **0.69** | 0.28 | **0.52** |

Two things it still gets wrong:

- **It underrates these players on serve**, by about 2 points in 100 on average. Jannik Sinner won 73% of
  his service points in these matches, and the model expects 65%. So for men's service points it ranks
  players well, but its numbers are no closer on average than one number for everyone.
- **The cards may cost a little accuracy on common openings.** Across 140 men's and women's openings, the
  average error went from 1.8 to 2.0 points. A gap that small could be chance.

**Can you trust the win chance in the middle of a rally?** We stopped real points at 5,000 random moments
(1,297 matches, each moment equally likely) and let the model play each one out 200 times:

| The model said the server wins | Moments | It said, on average | Server really won |
|---|---|---|---|
| 30-40% | 207 | 37% | 39% |
| 40-50% | 1,288 | 46% | 45% |
| 50-60% | 2,020 | 55% | 55% |
| 60-70% | 1,268 | 64% | 65% |
| 70-80% | 175 | 73% | 67% |

So its percentages can be taken at face value, except perhaps the highest ones, where there are few examples.
Being right on average isn't the same as being informative, so we also scored it against simple guesses
(Brier score, lower is better; a coin flip gets 0.2500):

| | All moments | After 5 or more shots |
|---|---|---|
| Always the tour average | 0.2475 | 0.2516 |
| A table of who usually wins after the last shot played | 0.2412 | 0.2459 |
| The model | **0.2404** | **0.2423** |

It clearly beats the average (by 0.0071, give or take 0.0012). Its lead over the table is too small to be
sure of (0.0008, give or take 0.0008), though it looks bigger in long rallies (0.0035, give or take 0.0021).
Most of what decides a point can't be seen in this data, which has no ball speed or exact positions.

The training length and the share of hidden names were chosen on the validation matches
(January to June 2025), not on these.

## Results of the original shots-only model (5,000 training steps, 1.3M parameters)

| | Value |
|---|---|
| Test loss: unigram / bigram / **transformer** | 4.310 / 2.906 / **2.394** |
| First-serve ace rate: model vs. actual | 9.3% vs. 8.0% |
| First-serve fault rate: model vs. actual | 38.1% vs. 36.8% |

Loss is cross-entropy (lower is better). $e^{-\text{loss}}$ is the average probability the
model gave the shot that actually came next: about **9%** for the transformer (≈ choosing
among 11 shots), versus 1.3% for the unigram baseline.

Example point written by the model:

> serve wide → forehand down the middle (deep) → forehand down the middle (approaching) →
> forehand to the forehand side → forehand volley to the backhand side (into the net, unforced error)

## Options

| Flag | Default | Meaning |
|---|---|---|
| `--steps` | 2000 | Training batches |
| `--dim` / `--layers` / `--heads` | 128 / 4 / 4 | Model size |
| `--seq-len` | 256 | Shots of context (~40 points) |
| `--lr` | 1e-3 | Adam learning rate |
| `--device` | auto | `cpu`, `mps` (Apple GPU) or `cuda` |
| `--skip-train` | off | Reuse the saved checkpoint |

## Data and credit

Shot data: [Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject)
by Jeff Sackmann and volunteer charters, licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (attribution,
non-commercial, share alike). The data is **not** included in this repository;
`download_data.py` fetches it from the source. Shot-code meanings follow the project's
[quick-start guide](http://www.tennisabstract.com/blog/2015/09/23/the-match-charting-project-quick-start-guide/).

Model design follows [CMU 10-202: Introduction to Modern AI](https://modernaicourse.org/) (HW4/HW5).

The player photos are from Wikimedia Commons, each under its own license. We cropped them and removed the
backgrounds. `web/credits.html` lists every photographer, license and original.
