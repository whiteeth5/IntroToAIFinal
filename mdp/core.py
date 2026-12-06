"""Generic finite MDP container.

T[s][a] -> [(prob, s')]   and   R(s, a, s') -> float

Internally stored as dense numpy arrays P[a, s, s'] and Rm[a, s, s'] so the
solvers are short and fast. States and actions can be any hashable objects
(the warehouse uses the shared State / Action schemas).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Hashable, List, Sequence, Tuple

import numpy as np


@dataclass
class TabularMDP:
    states: List[Hashable]
    actions: List[Hashable]
    P: np.ndarray   # shape (A, S, S): P[a, s, s'] = Pr(s' | s, a)
    Rm: np.ndarray  # shape (A, S, S): reward for the transition s --a--> s'
    gamma: float

    def __post_init__(self):
        self.s_index: Dict[Hashable, int] = {s: i for i, s in enumerate(self.states)}
        self.a_index: Dict[Hashable, int] = {a: i for i, a in enumerate(self.actions)}

    # --- sizes -------------------------------------------------------------
    @property
    def n_states(self) -> int:
        return len(self.states)

    @property
    def n_actions(self) -> int:
        return len(self.actions)

    # --- the T / R views named in the plan -------------------------------
    def T(self, s, a) -> List[Tuple[float, Hashable]]:
        si, ai = self.s_index[s], self.a_index[a]
        row = self.P[ai, si]
        return [(float(row[j]), self.states[j]) for j in np.nonzero(row)[0]]

    def R(self, s, a, s2) -> float:
        return float(self.Rm[self.a_index[a], self.s_index[s], self.s_index[s2]])

    def expected_reward(self) -> np.ndarray:
        """r[a, s] = sum_s' P(s'|s,a) R(s,a,s')."""
        return (self.P * self.Rm).sum(axis=2)

    # --- construction --------------------------------------------------
    @classmethod
    def from_outcomes(cls, states: Sequence, actions: Sequence, outcome_fn, gamma: float):
        """Build from outcome_fn(s, a) -> [(prob, s', reward), ...].

        Several raw outcomes can lead to the same s' with different rewards
        (e.g. an order completed AND a new one arrived). They are merged into
        P(s'|s,a) and R(s,a,s') = E[reward | s, a, s'], which leaves every
        expected value (and therefore the optimal policy) unchanged.
        """
        states, actions = list(states), list(actions)
        idx = {s: i for i, s in enumerate(states)}
        S, A = len(states), len(actions)
        P = np.zeros((A, S, S))
        RW = np.zeros((A, S, S))  # probability-weighted reward sums
        for ai, a in enumerate(actions):
            for si, s in enumerate(states):
                for p, s2, r in outcome_fn(s, a):
                    if p <= 0:
                        continue
                    j = idx[s2]
                    P[ai, si, j] += p
                    RW[ai, si, j] += p * r
        Rm = np.divide(RW, P, out=np.zeros_like(RW), where=P > 0)
        return cls(states, actions, P, Rm, gamma)

    # --- checks ------------------------------------------------------------
    def validate(self, atol: float = 1e-9) -> None:
        """Every (s, a) row sums to 1 and every state has an action."""
        assert self.P.shape == (self.n_actions, self.n_states, self.n_states)
        assert (self.P >= -atol).all(), "negative probability"
        sums = self.P.sum(axis=2)
        bad = np.argwhere(np.abs(sums - 1.0) > atol)
        assert len(bad) == 0, f"rows not summing to 1: {[(self.actions[a], self.states[s]) for a, s in bad[:5]]}"
        assert self.n_actions >= 1
        assert 0 <= self.gamma < 1
