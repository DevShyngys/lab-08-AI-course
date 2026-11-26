"""The program as a stranger runs it: python -m shoplearn, from the repository root."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True, timeout=300)


def train(out, days, *extra, fee=200, seed=1):
    return run("train", "--fee", fee, "--days", days, "--seed", seed, "--out", out, *extra)


def evaluate(path):
    result = run("evaluate", path)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def assert_clean_failure(result):
    assert result.returncode != 0
    assert result.stderr.strip(), "a failure must say what is wrong"
    assert "Traceback" not in result.stderr
    assert len(result.stderr.strip().splitlines()) <= 3


# -- train / resume / evaluate ----------------------------------------------------------------

@pytest.mark.parametrize("a,b", [(100, 200), (1500, 1500)])
def test_resume_in_two_sessions_equals_one_session(tmp_path, a, b):
    once, twice = tmp_path / "once.json", tmp_path / "twice.json"
    assert train(once, a + b).returncode == 0
    assert train(twice, a).returncode == 0
    assert train(twice, b, "--resume", twice).returncode == 0  # same file in and out
    first, second = evaluate(once), evaluate(twice)
    assert first["q_sha256"] == second["q_sha256"]
    assert second["days_trained"] == a + b


def test_three_sessions_with_custom_settings(tmp_path):
    settings = ["--alpha", "0.3", "--half-life", "inf", "--epsilon", "0.1"]
    once, parts = tmp_path / "once.json", tmp_path / "parts.json"
    assert train(once, 600, *settings, fee=50, seed=9).returncode == 0
    assert train(parts, 100, *settings, fee=50, seed=9).returncode == 0
    assert train(parts, 250, "--resume", parts, fee=50, seed=9).returncode == 0   # saved values apply
    assert train(parts, 250, "--resume", parts, *settings, fee=50, seed=9).returncode == 0
    assert evaluate(once)["q_sha256"] == evaluate(parts)["q_sha256"]


def test_evaluate_reports_the_contract_keys(tmp_path):
    path = tmp_path / "ck.json"
    train(path, 2000)
    report = evaluate(path)
    assert {"days_trained", "fee", "seed", "score", "optimum", "regret", "policy",
            "q_sha256"} <= report.keys()
    assert (report["days_trained"], report["fee"], report["seed"]) == (2000, 200, 1)
    assert len(report["policy"]) == 11 and all(isinstance(a, int) for a in report["policy"])
    assert report["regret"] == pytest.approx(report["optimum"] - report["score"])
    assert report["regret"] >= -1e-6
    assert len(report["q_sha256"]) == 64


def test_same_command_same_table(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    train(a, 1000)
    train(b, 1000)
    assert evaluate(a)["q_sha256"] == evaluate(b)["q_sha256"]
    assert a.read_bytes() == b.read_bytes()


def test_compare_prints_one_json_object():
    result = run("compare", "--fee", 200, "--days", 500, "--n-seeds", 2)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert (report["fee"], report["days"], report["n_seeds"]) == (200, 500, 2)
    names = [r["route"] for r in report["routes"]]
    assert names == ["order-up-to sweep", "value iteration", "Q-learning"]
    for route in report["routes"]:
        assert {"route", "runs", "regret_mean", "score_sd"} <= route.keys()


# -- failures: non-zero exit, short message, no traceback, --out untouched --------------------

@pytest.mark.parametrize("args", [
    ["train", "--days", 10, "--seed", 0, "--out", "X"],                  # --fee missing
    ["train", "--fee", -1, "--days", 10, "--seed", 0, "--out", "X"],
    ["train", "--fee", 1.5, "--days", 10, "--seed", 0, "--out", "X"],
    ["train", "--fee", 0, "--days", 0, "--seed", 0, "--out", "X"],
    ["train", "--fee", 0, "--days", 10, "--seed", -3, "--out", "X"],
    ["train", "--fee", 0, "--days", 10, "--seed", 0, "--out", "X", "--alpha", 0],
    ["train", "--fee", 0, "--days", 10, "--seed", 0, "--out", "X", "--alpha", 2],
    ["train", "--fee", 0, "--days", 10, "--seed", 0, "--out", "X", "--half-life", 0],
    ["train", "--fee", 0, "--days", 10, "--seed", 0, "--out", "X", "--half-life", "nan"],
    ["train", "--fee", 0, "--days", 10, "--seed", 0, "--out", "X", "--epsilon", 1.01],
    ["compare", "--fee", 0, "--days", 10, "--n-seeds", 1],
    ["evaluate"],
    ["fly"],
    [],
])
def test_bad_arguments(tmp_path, args):
    args = [tmp_path / "out.json" if a == "X" else a for a in args]
    assert_clean_failure(run(*args))
    assert not (tmp_path / "out.json").exists()


@pytest.mark.parametrize("flag,value", [("--fee", 100), ("--seed", 2), ("--alpha", 0.4),
                                        ("--half-life", 10), ("--epsilon", 0.3)])
def test_resume_with_mismatched_setting(tmp_path, flag, value):
    saved, out = tmp_path / "saved.json", tmp_path / "out.json"
    train(saved, 100)
    before = saved.read_bytes()
    args = {"--fee": 200, "--seed": 1}
    if flag in args:
        args[flag] = value
        extra = []
    else:
        extra = [flag, value]
    result = train(out, 10, "--resume", saved, *extra, fee=args["--fee"], seed=args["--seed"])
    assert_clean_failure(result)
    assert "match" in result.stderr
    assert not out.exists()
    assert saved.read_bytes() == before


def test_resume_needs_fee_and_seed(tmp_path):
    saved = tmp_path / "saved.json"
    train(saved, 100)
    result = run("train", "--days", 10, "--resume", saved, "--out", saved)
    assert_clean_failure(result)


def test_missing_checkpoint(tmp_path):
    assert_clean_failure(run("evaluate", tmp_path / "nope.json"))
    result = train(tmp_path / "out.json", 10, "--resume", tmp_path / "nope.json")
    assert_clean_failure(result)
    assert not (tmp_path / "out.json").exists()


@pytest.mark.parametrize("damage", ["truncate", "empty", "version", "garbage", "edit"])
def test_damaged_checkpoint(tmp_path, damage):
    saved, out = tmp_path / "saved.json", tmp_path / "out.json"
    train(saved, 300)
    data = saved.read_bytes()
    if damage == "truncate":
        saved.write_bytes(data[: len(data) // 2])
    elif damage == "empty":
        saved.write_bytes(b"")
    elif damage == "garbage":
        saved.write_bytes(b"\x00\x01not json at all")
    else:
        doc = json.loads(data)
        if damage == "version":
            doc["version"] = 2
        else:
            doc["payload"]["q"][0][0] = 123.0
        saved.write_text(json.dumps(doc))
    assert_clean_failure(run("evaluate", saved))
    assert_clean_failure(train(out, 10, "--resume", saved))
    assert not out.exists()


def test_unwritable_out_is_a_clean_failure(tmp_path):
    result = train(tmp_path / "no" / "such" / "dir" / "ck.json", 10)
    assert_clean_failure(result)
