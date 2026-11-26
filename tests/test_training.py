"""The learner without files: one run equals run_q_learning, and a split run equals one run."""

import json

import numpy as np
import pytest

from lab08_core import greedy_policy, run_q_learning, score_policy
from shoplearn import GAMMA
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import Settings, Trainer


def trained(settings, *sessions):
    trainer = Trainer.start(settings)
    for days in sessions:
        trainer.train(days)
    return trainer


@pytest.mark.parametrize("fee,seed,days", [(0, 0, 3000), (200, 1, 2500), (100, 7, 999)])
def test_one_run_matches_run_q_learning(fee, seed, days):
    settings = Settings(fee=fee, seed=seed)
    trainer = trained(settings, days)
    reference = run_q_learning(settings.shop, GAMMA, days, seed, epsilon_greedy, q_update)
    policy = greedy_policy(trainer.q, trainer.mask)
    assert np.array_equal(policy.probs, reference.policy.probs)
    assert score_policy(settings.shop, policy, GAMMA) == reference.score


@pytest.mark.parametrize("a,b", [(1, 1), (99, 1), (100, 100), (101, 250), (1234, 766)])
def test_split_training_is_bit_identical(a, b):
    settings = Settings(fee=200, seed=3)
    once = trained(settings, a + b)
    twice = trained(settings, a, b)
    assert once.q.tobytes() == twice.q.tobytes()
    assert np.array_equal(once.visits, twice.visits)
    assert once.days_trained == twice.days_trained == a + b


@pytest.mark.parametrize("a,b", [(100, 50), (357, 643)])
def test_split_through_json_is_bit_identical(a, b):
    settings = Settings(fee=50, seed=11, alpha=0.3, half_life=float("inf"), epsilon=0.1)
    once = trained(settings, a + b)
    first = trained(settings, a)
    resumed = Trainer.from_state(json.loads(json.dumps(first.to_state())))
    resumed.train(b)
    assert once.q.tobytes() == resumed.q.tobytes()
    assert resumed.days_trained == a + b


def test_resume_does_not_replay_earlier_days(monkeypatch):
    first = trained(Settings(fee=200, seed=0), 5000)
    resumed = Trainer.from_state(json.loads(json.dumps(first.to_state())))
    calls = []
    original = resumed.env.step
    monkeypatch.setattr(resumed.env, "step", lambda a: calls.append(a) or original(a))
    resumed.train(10)
    assert len(calls) == 10


@pytest.mark.parametrize("kwargs", [dict(fee=-1, seed=0), dict(fee=0, seed=-1),
                                    dict(fee=0, seed=0, alpha=0.0), dict(fee=0, seed=0, alpha=1.5),
                                    dict(fee=0, seed=0, half_life=0.0),
                                    dict(fee=0, seed=0, epsilon=1.1)])
def test_settings_reject_values_out_of_range(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)


def test_from_state_rejects_wrong_table_shape():
    data = trained(Settings(fee=0, seed=0), 10).to_state()
    data["q"] = data["q"][:5]
    with pytest.raises(ValueError):
        Trainer.from_state(data)
