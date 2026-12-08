"""Compare a learned Q-policy with the offline MDP optimum (evaluation only).

This module DOES use the model (P, R) — but only to score policies after or
during training. The learner in rl/qlearning.py never calls anything here.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from mdp.core import TabularMDP
from shared.config import get
from mdp.solvers import evaluate_policy, q_values

NEAR_TOL = get("rl.near_tol")  # config.toml [rl]; an action counts as "near-optimal" if Q*(s,a) >= V*(s) - NEAR_TOL


def compare_policies(mdp: TabularMDP, learned: np.ndarray, optimal: np.ndarray,
                     V_star: np.ndarray, start_index: int,
                     visits: Optional[np.ndarray] = None,
                     min_visits: Optional[int] = None) -> Dict:
    min_visits = get("rl.min_visits") if min_visits is None else min_visits
    Q_star = q_values(mdp, V_star)                       # (A, S)
    S = np.arange(mdp.n_states)
    V_learned = evaluate_policy(mdp, learned)
    strict = learned == optimal
    near = Q_star[learned, S] >= V_star - NEAR_TOL
    out = {
        "agree_strict_all": float(strict.mean()),
        "agree_near_all": float(near.mean()),
        "value_gap_mean": float((V_star - V_learned).mean()),
        "value_gap_start": float(V_star[start_index] - V_learned[start_index]),
        "V_start_learned": float(V_learned[start_index]),
        "V_start_optimal": float(V_star[start_index]),
    }
    if visits is not None:
        seen = visits.sum(axis=1) >= min_visits
        out["n_visited_states"] = int(seen.sum())
        out["agree_strict_visited"] = float(strict[seen].mean()) if seen.any() else float("nan")
        out["agree_near_visited"] = float(near[seen].mean()) if seen.any() else float("nan")
    return out


def start_value_fn(mdp: TabularMDP, start_index: int):
    """policy -> V^pi(start), for learning curves (evaluation only)."""
    return lambda policy: float(evaluate_policy(mdp, policy)[start_index])
