"""Tabular Q-learning that learns only from interaction (Component 4).

The learner sees nothing but an environment object with
    env.step(s, a) -> (s', r)
plus the lists of states and actions. It never reads a transition model or a
reward table: this module imports nothing from mdp/ on purpose.

Update rule (per step):
    Q(s,a) <- Q(s,a) + alpha(s,a) * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]
with a decaying, per state-action learning rate alpha = 1 / N(s,a)^alpha_power
(alpha_power = 0.6 by default; set in config.toml [rl]).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Hashable, List, Optional, Sequence

import numpy as np

from shared.config import config_defaults, get
from shared.logging_hooks import EventLogger, NULL_LOGGER


# ---------------------------------------------------------------- exploration
@dataclass(frozen=True)
@config_defaults("rl.epsilon_decay")   # values: config.toml [rl.epsilon_decay]
class EpsilonDecay:
    """Strategy A: Q starts at 0; epsilon decays exponentially from `start`
    to `end`, reaching `end` after `decay_frac` of training, then stays."""
    start: float = 1.0
    end: float = 0.05
    decay_frac: float = 0.7
    q_init: float = 0.0
    name: str = "epsilon-decay"

    def epsilon(self, episode: int, n_episodes: int) -> float:
        frac = min(1.0, episode / max(1.0, self.decay_frac * n_episodes))
        return self.start * (self.end / self.start) ** frac


@dataclass(frozen=True)
@config_defaults("rl.optimistic")   # values: config.toml [rl.optimistic]
class Optimistic:
    """Strategy B: every Q starts at an optimistic value, so untried actions look
    better than they are; plus a small fixed epsilon (allowed by the brief)."""
    q_init: float = 20.0
    eps: float = 0.05
    name: str = "optimistic"

    def epsilon(self, episode: int, n_episodes: int) -> float:
        return self.eps


# ---------------------------------------------------------------- result
@dataclass
class TrainResult:
    Q: np.ndarray                      # (S, A)
    visits: np.ndarray                 # (S, A) update counts
    episode_returns: List[float]       # undiscounted reward per episode
    episode_events: List[int]          # count of `event_fn` hits per episode
    eval_episodes: List[int] = field(default_factory=list)
    eval_values: List[float] = field(default_factory=list)

    def greedy_policy(self) -> np.ndarray:
        """Deterministic greedy policy (lowest action index wins ties)."""
        return np.argmax(self.Q, axis=1)


# ---------------------------------------------------------------- learner
def train(env, states: Sequence[Hashable], actions: Sequence[Hashable], start_state: Hashable,
          n_episodes: int, steps_per_episode: int, strategy, gamma: float, seed: int,
          alpha_power: Optional[float] = None,
          event_fn: Optional[Callable] = None,
          eval_fn: Optional[Callable[[np.ndarray], float]] = None, eval_every: Optional[int] = None,
          logger: EventLogger = NULL_LOGGER) -> TrainResult:
    """Train one Q-learning agent.

    env        : object with step(s, a) -> (s', r); its own RNG is seeded by the caller
    seed       : seeds the agent's exploration RNG (separate from the env's RNG)
    event_fn   : optional (s, a, s2, r) -> bool, counted per episode (e.g. battery died)
    eval_fn    : optional policy -> value, called every `eval_every` episodes.
                 Evaluation only (for plots); the agent never sees its output.
    """
    alpha_power = get("rl.alpha_power") if alpha_power is None else alpha_power
    eval_every = get("rl.eval_every") if eval_every is None else eval_every
    s_idx = {s: i for i, s in enumerate(states)}
    S, A = len(states), len(actions)
    rng = np.random.default_rng(seed)
    Q = np.full((S, A), float(strategy.q_init))
    N = np.zeros((S, A))
    res = TrainResult(Q, N, [], [])

    for ep in range(n_episodes):
        eps = strategy.epsilon(ep, n_episodes)
        s = start_state
        si = s_idx[s]
        total, events = 0.0, 0
        for _ in range(steps_per_episode):
            if rng.random() < eps:
                ai = int(rng.integers(A))
            else:  # greedy, random tie-break (matters with optimistic init)
                row = Q[si]
                best = np.flatnonzero(row == row.max())
                ai = int(best[0] if len(best) == 1 else rng.choice(best))
            s2, r = env.step(s, actions[ai])
            s2i = s_idx[s2]
            N[si, ai] += 1
            alpha = 1.0 / N[si, ai] ** alpha_power
            Q[si, ai] += alpha * (r + gamma * Q[s2i].max() - Q[si, ai])
            total += r
            if event_fn is not None and event_fn(s, actions[ai], s2, r):
                events += 1
            s, si = s2, s2i
        res.episode_returns.append(total)
        res.episode_events.append(events)
        if eval_fn is not None and ((ep + 1) % eval_every == 0 or ep == 0):
            v = float(eval_fn(np.argmax(Q, axis=1)))
            res.eval_episodes.append(ep + 1)
            res.eval_values.append(v)
            logger.log("rl", "eval", ep + 1, {"strategy": strategy.name, "seed": seed,
                                               "value": v, "epsilon": eps})
    return res
