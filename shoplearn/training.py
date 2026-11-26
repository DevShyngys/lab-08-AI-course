"""Q-learning that can stop after any day and continue later exactly where it was.

The loop is the one in ``lab08_core.run_q_learning``, unrolled into an object whose whole state
(the table, the visit counts, both random generators, the shop and the current stock) can be
taken out and put back. Training A days, saving, and training B more days therefore gives the
same table, bit for bit, as training A + B days at once, without replaying the first A days.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask

from . import GAMMA
from .learners import epsilon_greedy, q_update


@dataclass(frozen=True)
class Settings:
    """What defines one training run. Fixed for the life of a checkpoint."""

    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2

    def __post_init__(self) -> None:
        if isinstance(self.fee, bool) or not isinstance(self.fee, int) or self.fee < 0:
            raise ValueError(f"fee must be an integer >= 0, got {self.fee!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"seed must be an integer >= 0, got {self.seed!r}")
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha!r}")
        if not (self.half_life > 0) or math.isnan(self.half_life):
            raise ValueError(f"half-life must be > 0 (or inf), got {self.half_life!r}")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError(f"epsilon must be in [0, 1], got {self.epsilon!r}")

    @property
    def shop(self) -> ShopParams:
        """The shop these settings train on."""
        return ShopParams(order_fixed_cost=self.fee)


@dataclass
class Trainer:
    """A Q-learning run in progress. Create one with ``Trainer.start``, then call ``train``."""

    settings: Settings
    q: np.ndarray
    visits: np.ndarray
    env: InventoryEnv
    agent_rng: np.random.Generator
    state: int
    days_trained: int = 0
    mask: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.mask = legal_mask(self.settings.shop)

    @classmethod
    def start(cls, settings: Settings) -> Trainer:
        """Day 0 of a run: the same seeding and set-up as ``run_q_learning``."""
        env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
        env = InventoryEnv(settings.shop)
        mask = legal_mask(settings.shop)
        q = np.zeros(mask.shape)
        q[~mask] = -np.inf
        state, _ = env.reset(seed=env_seed)
        return cls(settings, q, np.zeros(mask.shape), env,
                   np.random.default_rng(agent_seed), int(state))

    def train(self, days: int) -> None:
        """Live ``days`` more days in the shop, one Q-learning update per day."""
        if days < 1:
            raise ValueError("days must be at least 1")
        s = self.settings
        q, visits, mask, env, rng = self.q, self.visits, self.mask, self.env, self.agent_rng
        state = self.state
        for _ in range(days):
            action = int(epsilon_greedy(q, state, s.epsilon, mask, rng))
            next_state, reward, terminated, truncated, _ = env.step(action)
            step = s.alpha / (1.0 + visits[state, action] / s.half_life)
            visits[state, action] += 1
            q_update(q, state, action, reward, next_state, step, GAMMA, mask)
            state = next_state
            if terminated or truncated:
                state, _ = env.reset()  # seed=None keeps the demand stream going
        self.state = int(state)
        self.days_trained += days

    # -- the part that remembers ---------------------------------------------------------------

    def to_state(self) -> dict[str, Any]:
        """Everything needed to continue, as plain values ``json`` can write."""
        s = self.settings
        return {
            "settings": {"fee": s.fee, "seed": s.seed, "alpha": s.alpha,
                         "half_life": "inf" if math.isinf(s.half_life) else s.half_life,
                         "epsilon": s.epsilon},
            "days_trained": self.days_trained,
            "state": self.state,
            "q": [[None if not self.mask[i, j] else float(self.q[i, j])
                   for j in range(self.q.shape[1])] for i in range(self.q.shape[0])],
            "visits": self.visits.astype(int).tolist(),
            "env": self.env.get_state(),
            "agent_rng": self.agent_rng.bit_generator.state,
        }

    @classmethod
    def from_state(cls, data: dict[str, Any]) -> Trainer:
        """Rebuild a trainer from ``to_state``. Raises ``ValueError`` if anything is off."""
        try:
            raw = data["settings"]
            half_life = raw["half_life"]
            settings = Settings(fee=raw["fee"], seed=raw["seed"], alpha=float(raw["alpha"]),
                                half_life=math.inf if half_life == "inf" else float(half_life),
                                epsilon=float(raw["epsilon"]))
            mask = legal_mask(settings.shop)
            q = np.array([[-np.inf if x is None else float(x) for x in row]
                          for row in data["q"]], dtype=float)
            visits = np.array(data["visits"], dtype=float)
            if q.shape != mask.shape or visits.shape != mask.shape:
                raise ValueError(f"tables must have shape {mask.shape}")
            if not np.array_equal(np.isfinite(q), mask):
                raise ValueError("the table's legal entries do not match the shop")
            if (visits < 0).any() or (visits[~mask] != 0).any():
                raise ValueError("visit counts are invalid")
            days, state = data["days_trained"], data["state"]
            if not isinstance(days, int) or days < 0:
                raise ValueError("days_trained must be an integer >= 0")
            if not isinstance(state, int) or not 0 <= state < mask.shape[0]:
                raise ValueError("the current stock is out of range")
            env = InventoryEnv(settings.shop)
            env.set_state(data["env"])
            if env.get_state()["stock"] != state:
                raise ValueError("the saved stock and the shop's stock disagree")
            rng = np.random.default_rng(0)
            rng.bit_generator.state = data["agent_rng"]
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"checkpoint content is invalid: {exc}") from exc
        return cls(settings, q, visits, env, rng, state, days)
