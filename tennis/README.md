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
python download_data.py          # ~130 MB of match data into data/raw/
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

## Results (5,000 training steps, 1.3M parameters)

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
