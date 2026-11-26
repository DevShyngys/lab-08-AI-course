"""My three functions from Lab 07: value iteration's backup and Q-learning's choice and update.

The signatures are the ones the harness in ``lab08_core`` calls.
"""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray,
                   v: np.ndarray, gamma: float) -> np.ndarray:
    """One-step lookahead: ``q[s, a] = R[s, a] + gamma * sum_s2 P[a, s, s2] * v[s2]``.

    Args:
        p_next: Transition table, shape ``(actions, states, states)``.
        reward: Expected reward, shape ``(states, actions)``.
        mask: Legal orders, shape ``(states, actions)``.
        v: Current value of every state, shape ``(states,)``.
        gamma: Discount factor.

    Returns:
        ``q`` of shape ``(states, actions)``, ``-inf`` on orders that do not fit.
    """
    q = reward + gamma * (p_next @ v).T
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """With probability ``epsilon`` a uniformly random legal order, otherwise the best legal one.

    Ties between equally good orders go to the smaller order (``argmax`` returns the first).
    """
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """Move ``q[state, action]`` a step ``alpha`` towards ``r + gamma * max_a' q[next_state, a']``.

    The max runs over legal orders only. The update always looks ahead: the 100-day calendar cut
    is truncation, not termination. Changes ``q`` in place and returns nothing.
    """
    target = reward + gamma * np.max(q[next_state][mask[next_state]])
    q[state, action] += alpha * (target - q[state, action])
