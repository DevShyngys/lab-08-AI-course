# shoplearn — a shop learner that remembers

Lab 08 of *LLMs, Agentic AI and Reinforcement Learning* (Narxoz University).

My Lab 07 Q-learner for the one-product shop of Lecture 11.1, turned into a command-line program. It trains,
saves a checkpoint, and continues from it in a later session. Training in several sessions gives **exactly the
same Q table** as training once, and resuming does not replay the earlier days. It also evaluates a saved
policy against the optimum and compares the three routes of Lab 07.

The shop is synthetic (invented prices in tenge, invented demand). γ = 0.95 everywhere.

## Install

You need **Python 3.12** and git.

```bash
git clone https://github.com/DevShyngys/lab-08-AI-course.git
cd lab-08-AI-course
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pins every package with `==` (numpy and the test tools). All commands below are run
from the repository root with the virtual environment active.

## Run the tests

```bash
python -m pytest
```

The same tests run on GitHub Actions on every push (`.github/workflows/tests.yml`).

## Train, resume, evaluate

```bash
mkdir -p checkpoints

# session 1: 20,000 days on the shop with a 200-tenge delivery fee
python -m shoplearn train --fee 200 --days 20000 --seed 0 --out checkpoints/shop.json

# session 2: 10,000 more days, continuing where session 1 stopped
python -m shoplearn train --fee 200 --days 10000 --seed 0 --resume checkpoints/shop.json --out checkpoints/shop.json

# how good is the saved policy?
python -m shoplearn evaluate checkpoints/shop.json
```

On my machine the last command printed (one line, shown wrapped):

```json
{"days_trained": 30000, "fee": 200, "seed": 0, "score": 6006.553309045128,
 "optimum": 6065.478214693594, "regret": 58.92490564846594,
 "policy": [5, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0],
 "q_sha256": "40c5a27d43284888e0b138433eaa2f60412a0eae4fbf6f9b4899033f509540f0"}
```

Training 30,000 days in one session (`--days 30000`, no `--resume`) prints the same `q_sha256`.

### Commands

```
python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE]
                          [--alpha A] [--half-life H] [--epsilon E]
python -m shoplearn evaluate FILE
python -m shoplearn compare --fee F --days N --n-seeds K
```

| argument | meaning | allowed |
|---|---|---|
| `--fee` | delivery fee per day with an order (tenge) | integer ≥ 0 |
| `--days` | days to train in **this** run (train) / Q-learning days (compare) | integer ≥ 1 |
| `--seed` | seed of the run | integer ≥ 0 |
| `--out` | checkpoint to write (may be the same file as `--resume`) | path in an existing folder |
| `--resume` | checkpoint to continue from | an existing checkpoint |
| `--alpha` | first step size, default 0.5 | in (0, 1] |
| `--half-life` | step-size half-life in visits, default 50 | > 0, `inf` allowed |
| `--epsilon` | exploration, default 0.2 | in [0, 1] |
| `--n-seeds` | compare over seeds 0 … K−1 | integer ≥ 2 |

When resuming, `--fee` and `--seed` must be given and must match the checkpoint. `--alpha`, `--half-life`
and `--epsilon` can be left out (the saved values are used); if given, they must match.

- **`evaluate`** prints one JSON object: `days_trained`, `fee`, `seed`, `score` (exact discounted return of
  the greedy policy), `optimum` (value iteration with my `bellman_backup`), `regret`, `policy` (the order for
  stock 0 … 10) and `q_sha256` (a fingerprint of the Q table).
- **`compare`** runs the order-up-to sweep, value iteration and Q-learning (`compare_strategies` from
  Lab 07) and prints one JSON object with one entry per route. Example:
  `python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3`.

### Errors

A missing, truncated, edited or wrong-version checkpoint, a missing or out-of-range argument, or a resume
whose settings do not match the checkpoint: the program prints one line starting with `error:` on standard
error, exits with a non-zero code (2 for argument problems, 1 for checkpoint problems) and does not write
`--out`.

## Layout

```
lab08_core.py          the shop, the three routes and the checks (supplied, unchanged)
shoplearn/
  learners.py          my Lab 07 functions: bellman_backup, epsilon_greedy, q_update
  training.py          Settings, and Trainer: Q-learning that can stop and continue
  checkpoint.py        versioned JSON checkpoint with a checksum, atomic writes
  cli.py, __main__.py  the command line
tests/                 pytest tests (learners, training, checkpoints, the CLI end to end)
.github/workflows/     CI: the tests on every push
DESIGN.md              what is saved and why, tools, failure behaviour, AI use
```

Design decisions are in [DESIGN.md](DESIGN.md).
