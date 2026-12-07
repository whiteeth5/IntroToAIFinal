"""Sampling interface for Q-learning (Days 3-4).

env.step(s, a) -> (s', r) samples one raw outcome. Q-learning must learn ONLY
through this function: it never sees P, R, or the outcome list.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from shared.schemas import (Action, Battery, Congestion, QueueLevel, State,
                            Zone, make_rng)

from .warehouse import WarehouseParams, outcomes


class WarehouseEnv:
    def __init__(self, params: WarehouseParams = WarehouseParams(), seed: int = 0):
        self._params = params
        self._rng = make_rng(seed)
        self._cache = {}

    @property
    def gamma(self) -> float:
        return self._params.gamma

    def reset(self, start: Optional[State] = None) -> State:
        if start is not None:
            return start
        return State(Battery.HIGH, Zone.DOCK, QueueLevel.EMPTY, Congestion.LOW)

    def step(self, s: State, a: Action) -> Tuple[State, float]:
        key = (s, a)
        if key not in self._cache:
            outs = outcomes(s, a, self._params)
            cum = np.cumsum([o[0] for o in outs])
            cum[-1] = 1.0
            self._cache[key] = (outs, cum)
        outs, cum = self._cache[key]
        i = int(np.searchsorted(cum, self._rng.random(), side="right"))
        _, s2, r = outs[min(i, len(outs) - 1)]
        return s2, r
