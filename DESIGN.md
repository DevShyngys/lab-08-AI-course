# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Fee, seed | Saved (`settings`) | They define the run. `--resume` checks them against `--fee` / `--seed`, and `evaluate` reports them. |
| α, half-life, ε | Saved (`settings`) | The step-size schedule and the exploration must stay the same, or the continued table would differ from a one-session run. A resume may leave them out. |
| Q table (11 × 11) | Saved (`q`, with `null` for orders that do not fit) | It is what was learned. JSON writes floats with Python's shortest round-trip repr, so every value comes back bit for bit. |
| Visit counts per (stock, order) | Saved (`visits`) | The step size of the next update is `α / (1 + n / half-life)`, so without `n` the next update would be different. |
| Agent's random generator (ε-greedy) | Saved (`agent_rng`, the PCG64 state) | The next random draw has to be the one a one-session run would make. Re-seeding would restart the stream from the beginning. |
| Shop: demand generator, stock, day of the episode | Saved (`env`, from `InventoryEnv.get_state()`) | The next day's demand and where the 100-day calendar cut falls both depend on it. |
| Current stock seen by the agent | Saved (`state`), checked against `env.stock` | It is the state of the next update. If the two disagree, the file is rejected as damaged. |
| Days trained so far | Saved (`days_trained`) | Reported by `evaluate`. Not needed to continue. |
| Format name, version, SHA-256 of the payload | Saved (envelope) | They let the program reject a foreign file, a future version, or a damaged or edited one. |
| Legal-order mask, transition table, rewards | Recomputed from the fee | They are a pure function of the shop parameters, so storing them would only add a way for them to disagree. |
| Greedy policy, score, optimum, regret | Recomputed by `evaluate` | Derived from Q and the fee in about 0.1 s. Value iteration runs with my `bellman_backup`. |

**Why not save only fee, seed and days and replay?** The program is deterministic, so replaying would give
the same table. But the task requires that resuming does not replay the earlier days, and replaying has real
costs:

- *Time grows with history.* On my machine 100,000 days took about 1.5 s (`train --days 100000`). Replay makes
  every resume pay again for every day so far, so total time grows quadratically with the number of sessions.
  A checkpoint is 2,790 bytes whatever the number of days, and loading it is constant time.
- *It breaks when the code changes.* Replay gives the same table only if the learner functions, the loop, numpy's
  generator and the floating-point behaviour are all identical to the original run. A one-character change to
  `q_update`, or a numpy upgrade that changes a random stream, would silently produce a different table under
  the same checkpoint. A saved table stays what was learned.
- *In a real shop the days cannot be replayed.* They happened once. Saving the state is the only option that
  would also work with real data.

## 2. Tools and storage

- **Checkpoint format: JSON with a version number and a SHA-256 checksum, written atomically.** I considered
  `numpy.savez` (`.npz`). It stores arrays natively, but the generator states are nested dicts with
  128-bit integers that do not fit an array, and `np.load` would need `allow_pickle` for them. JSON holds
  everything in one human-readable file, round-trips floats exactly, has big integers, and `InventoryEnv.get_state()`
  is already designed for it. The checksum catches truncation and hand edits that still parse. The temp-file
  + `os.replace` write means a crash never leaves a half-written file under the real name. I rejected `pickle`
  outright: loading a pickle can run arbitrary code, and its format depends on the class layout.
- **Command line library: `argparse` (standard library).** I considered `click`/`typer`. They are nicer for big
  CLIs, but they would add a dependency for three subcommands. `argparse` with custom type functions does the
  range checks (`--alpha` in (0, 1], `--half-life` > 0 or `inf`, …). I override `error()` so every argument
  problem becomes the same one-line `error:` message as the other failures.
- **Test tool: `pytest`.** I considered `unittest`. pytest's `parametrize` lets one test cover many splits (A, B)
  and many kinds of damage, `tmp_path` gives each test its own folder for checkpoints, and `monkeypatch` let me
  count `env.step` calls to prove that resuming does not replay. 66 tests, about 9 s.
- **Dependency pinning: `requirements.txt` with exact `==` versions** (numpy 2.2.6, pytest 8.3.5 and pytest's own
  dependencies). I considered `uv sync` with `uv.lock`. It is stricter (hashes, a full lock), but it asks the
  grader and CI to install uv, while `pip` comes with Python. With one runtime dependency, the pins cover the
  whole tree. I checked them in a fresh Python 3.12.3 virtual environment.
- **CI: GitHub Actions** (`.github/workflows/tests.yml`), on every push and pull request, Python 3.12 on Ubuntu
  and macOS. It installs the pins, runs pytest, then runs the README's train / resume / evaluate / compare
  commands as a smoke test. I considered GitLab CI or a pre-commit hook. The repository lives on GitHub, so
  Actions needs no extra account, and a hook only runs on my machine. macOS is in the matrix because the
  reference run was on a Mac.

## 3. Failure behaviour

All of these exit non-zero with one `error:` line on standard error, print no traceback, and do not write `--out`.

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint file missing | `error: checkpoint not found: …`, exit 1 | `test_cli.py::test_missing_checkpoint`, `test_checkpoint.py::test_missing_file` |
| Truncated or empty file | "damaged (not valid JSON, maybe truncated)", exit 1 | `test_cli.py::test_damaged_checkpoint[truncate/empty]`, `test_checkpoint.py::test_truncated_file` |
| Valid JSON but edited values | Checksum mismatch: "damaged (checksum does not match)", exit 1 | `test_damaged_checkpoint[edit]`, `test_edited_value_is_detected` |
| Unknown format version | "format version 2 is not supported (this program reads version 1)", exit 1 | `test_damaged_checkpoint[version]`, `test_unknown_version` |
| A file that is not a checkpoint (other JSON, binary) | "not a shoplearn checkpoint", or damaged, exit 1 | `test_other_json_file`, `test_binary_garbage`, `test_damaged_checkpoint[garbage]` |
| Consistent checksum but impossible content (stock 42, wrong shape) | "damaged (checkpoint content is invalid …)", exit 1 | `test_valid_checksum_but_bad_content`, `test_from_state_rejects_wrong_table_shape` |
| Argument missing, not a number, or out of range | argparse message, e.g. "argument --days: must be an integer >= 1", exit 2 | `test_cli.py::test_bad_arguments` (14 cases) |
| Resume with `--fee`, `--seed`, `--alpha`, `--half-life` or `--epsilon` different from the file | "--fee 100 does not match the checkpoint (200)", exit 2. The checkpoint itself is untouched. | `test_resume_with_mismatched_setting` (5 cases) |
| `--out` in a folder that does not exist | "cannot write checkpoint …", exit 1, temp file removed | `test_unwritable_out_is_a_clean_failure` |

**One failure I do not handle: two processes writing the same `--out` at the same time.** Each write is atomic,
so the file is never half-written, but the last writer wins. If two sessions resume from the same checkpoint in
parallel, one session's days are silently lost. Handling it would take a lock file (`--out` + `.lock`, created
with `O_CREAT | O_EXCL`, removed on exit, with a stale-lock rule), or a generation counter in the checkpoint that
is checked before the rename, so the second writer gets a "checkpoint changed while you were training" error.

## 4. AI-use declaration

I did this lab together with **Claude (Anthropic)**, used as a coding assistant in the Claude desktop app (Cowork).
I led the work and used Claude to talk through approaches, write and revise code with me, and check my
understanding.

- **How we worked:** I worked from the assignment, decided what the program should do at each step and went
  through the design decisions with Claude: what has to be saved for a bit-identical resume (the generator states
  and the visit counts), how the checkpoint detects truncation and edits, and how errors are turned into one-line
  messages. `shoplearn/`, the tests in `tests/`, `pyproject.toml`, `requirements.txt`, the CI workflow,
  `README.md` and the first draft of this `DESIGN.md` were written in these sessions with Claude's help, and the
  commits were made during them. The three functions in `learners.py` come from my Lab 07, which I also did with
  Claude's help and ran in my Lab 07 notebook.
- **What I checked myself:** I installed from a fresh clone, ran the tests and the README commands, and went
  through the code so I can explain every part of it.
- All numbers in this file and in the README (timings, file size, scores, hashes, test counts) were printed by
  this program or by its test run.
