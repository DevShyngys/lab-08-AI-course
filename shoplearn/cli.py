"""The command line: ``python -m shoplearn train | evaluate | compare``.

Every expected failure (bad argument, missing or damaged checkpoint, settings that do not match
the checkpoint) ends with a one-line message on standard error and a non-zero exit code, never a
traceback, and never with ``--out`` written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np

from lab08_core import (ShopParams, compare_strategies, greedy_policy, run_value_iteration,
                        score_policy)

from . import GAMMA, checkpoint
from .checkpoint import CheckpointError
from .learners import bellman_backup, epsilon_greedy, q_update
from .training import Settings, Trainer

EXIT_ERROR = 1
EXIT_USAGE = 2


class UsageError(Exception):
    """An argument that is missing, out of range, or does not match the checkpoint."""


# -- argument types: each one rejects a bad value with a message argparse prints ----------------

def _int_at_least(minimum: int):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be an integer >= {minimum}, got {value}")
        return value
    return parse


def _float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from None
    if math.isnan(value):
        raise argparse.ArgumentTypeError("nan is not allowed")
    return value


def _alpha(text: str) -> float:
    value = _float(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text}")
    return value


def _half_life(text: str) -> float:
    value = _float(text)
    if not value > 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0 (inf allowed), got {text}")
    return value


def _epsilon(text: str) -> float:
    value = _float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {text}")
    return value


class _Parser(argparse.ArgumentParser):
    """argparse, but errors become ``UsageError`` so ``main`` prints one short line."""

    def error(self, message: str):  # type: ignore[override]
        raise UsageError(f"{self.prog}: {message}")


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="python -m shoplearn",
                     description="Train, resume, evaluate and compare the shop learner.")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)

    train = sub.add_parser("train", help="train Q-learning and save a checkpoint")
    train.add_argument("--fee", type=_int_at_least(0), required=True, help="delivery fee, integer >= 0")
    train.add_argument("--days", type=_int_at_least(1), required=True, help="days to train in this run")
    train.add_argument("--seed", type=_int_at_least(0), required=True, help="seed of the run")
    train.add_argument("--out", required=True, help="checkpoint file to write")
    train.add_argument("--resume", help="checkpoint file to continue from")
    train.add_argument("--alpha", type=_alpha, help="first step size, default 0.5")
    train.add_argument("--half-life", type=_half_life, help="step-size half-life in visits, default 50")
    train.add_argument("--epsilon", type=_epsilon, help="exploration, default 0.2")

    evaluate = sub.add_parser("evaluate", help="print how good a saved policy is, as JSON")
    evaluate.add_argument("file", help="checkpoint file")

    compare = sub.add_parser("compare", help="run the three routes of Lab 07, print JSON")
    compare.add_argument("--fee", type=_int_at_least(0), required=True, help="delivery fee, integer >= 0")
    compare.add_argument("--days", type=_int_at_least(1), required=True, help="Q-learning days")
    compare.add_argument("--n-seeds", type=_int_at_least(2), required=True, help="seeds 0..K-1, K >= 2")
    return parser


# -- commands ---------------------------------------------------------------------------------

def _resumed_trainer(args: argparse.Namespace) -> Trainer:
    trainer = checkpoint.load(args.resume)
    saved = trainer.settings
    given = {"fee": args.fee, "seed": args.seed, "alpha": args.alpha,
             "half-life": args.half_life, "epsilon": args.epsilon}
    stored = {"fee": saved.fee, "seed": saved.seed, "alpha": saved.alpha,
              "half-life": saved.half_life, "epsilon": saved.epsilon}
    for name, value in given.items():
        if value is not None and value != stored[name]:
            raise UsageError(f"--{name} {value} does not match the checkpoint ({stored[name]})")
    return trainer


def cmd_train(args: argparse.Namespace) -> dict[str, Any]:
    if args.resume:
        trainer = _resumed_trainer(args)
    else:
        trainer = Trainer.start(Settings(
            fee=args.fee, seed=args.seed,
            alpha=0.5 if args.alpha is None else args.alpha,
            half_life=50.0 if args.half_life is None else args.half_life,
            epsilon=0.2 if args.epsilon is None else args.epsilon))
    trainer.train(args.days)
    try:
        checkpoint.save(trainer, args.out)
    except OSError as exc:
        raise CheckpointError(f"cannot write checkpoint {args.out}: {exc.strerror or exc}") from None
    return {"out": args.out, "days_trained": trainer.days_trained,
            "fee": trainer.settings.fee, "seed": trainer.settings.seed}


def q_sha256(q: np.ndarray) -> str:
    """The table's fingerprint as the README defines it."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def cmd_evaluate(args: argparse.Namespace) -> dict[str, Any]:
    trainer = checkpoint.load(args.file)
    shop = trainer.settings.shop
    policy = greedy_policy(trainer.q, trainer.mask)
    score = score_policy(shop, policy, GAMMA)
    optimum = run_value_iteration(shop, GAMMA, bellman_backup).score
    return {"days_trained": trainer.days_trained, "fee": trainer.settings.fee,
            "seed": trainer.settings.seed, "score": score, "optimum": optimum,
            "regret": optimum - score,
            "policy": [int(a) for a in policy.probs.argmax(axis=1)],
            "q_sha256": q_sha256(trainer.q)}


def cmd_compare(args: argparse.Namespace) -> dict[str, Any]:
    result = compare_strategies(ShopParams(order_fixed_cost=args.fee), GAMMA,
                                backup=bellman_backup, choose_action=epsilon_greedy,
                                update=q_update, q_steps=args.days,
                                seeds=tuple(range(args.n_seeds)))
    keep = ("route", "runs", "regret_mean", "score_mean", "score_sd", "score_min", "score_max",
            "env_steps", "backups")  # wall-clock seconds left out: the output stays deterministic
    return {"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
            "optimum": result.optimum,
            "routes": [{k: row[k] for k in keep} for row in result.rows()]}


COMMANDS = {"train": cmd_train, "evaluate": cmd_evaluate, "compare": cmd_compare}


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command. Returns the exit code."""
    try:
        args = build_parser().parse_args(argv)
        output = COMMANDS[args.command](args)
    except UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except CheckpointError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        print("error: interrupted, nothing written", file=sys.stderr)
        return 130
    if args.command == "train":
        print(f"trained {output['days_trained']} days in total (fee {output['fee']}, "
              f"seed {output['seed']}), saved {output['out']}")
    else:
        print(json.dumps(output))
    return 0
