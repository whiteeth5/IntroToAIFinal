"""Value Iteration and Policy Iteration for a TabularMDP."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from shared.logging_hooks import EventLogger, NULL_LOGGER

from .core import TabularMDP

TIE_TOL = 1e-9  # Q-values closer than this count as a tie -> lowest action index wins


def q_values(mdp: TabularMDP, V: np.ndarray, gamma: Optional[float] = None) -> np.ndarray:
    """Q[a, s] = sum_s' P(s'|s,a) [R(s,a,s') + gamma V(s')]."""
    g = mdp.gamma if gamma is None else gamma
    return (mdp.P * (mdp.Rm + g * V[None, None, :])).sum(axis=2)


def greedy(Q: np.ndarray) -> np.ndarray:
    """argmax over actions with a deterministic tie-break (lowest index)."""
    best = Q.max(axis=0)
    return np.argmax(Q >= best[None, :] - TIE_TOL, axis=0)


@dataclass
class VIResult:
    V: np.ndarray
    policy: np.ndarray            # action index per state
    iterations: int               # number of Bellman sweeps
    theta: float                  # stopping threshold on max |V_k+1 - V_k|
    deltas: List[float]           # max change per sweep
    history: List[np.ndarray] = field(default_factory=list)  # V after each sweep (index 0 = V_0)


@dataclass
class PIResult:
    V: np.ndarray
    policy: np.ndarray
    iterations: int               # number of policy-improvement steps
    eval_sweeps: int              # total evaluation sweeps (0 for linear solve)
    policy_history: List[np.ndarray] = field(default_factory=list)
    value_history: List[np.ndarray] = field(default_factory=list)


def value_iteration(mdp: TabularMDP, theta: float = 1e-6, max_iter: int = 100_000,
                    gamma: Optional[float] = None, logger: EventLogger = NULL_LOGGER,
                    keep_history: bool = True) -> VIResult:
    g = mdp.gamma if gamma is None else gamma
    V = np.zeros(mdp.n_states)
    history = [V.copy()] if keep_history else []
    deltas: List[float] = []
    for k in range(1, max_iter + 1):
        Q = q_values(mdp, V, g)
        V_new = Q.max(axis=0)
        delta = float(np.max(np.abs(V_new - V)))
        V = V_new
        deltas.append(delta)
        if keep_history:
            history.append(V.copy())
        logger.log("mdp", "vi_sweep", k, {"delta": delta, "V": V.tolist(),
                                           "policy": greedy(Q).tolist()})
        if delta < theta:
            break
    policy = greedy(q_values(mdp, V, g))
    logger.log("mdp", "vi_done", k, {"iterations": k, "theta": theta})
    return VIResult(V, policy, k, theta, deltas, history)


def evaluate_policy(mdp: TabularMDP, policy: np.ndarray, gamma: Optional[float] = None) -> np.ndarray:
    """Exact policy evaluation: solve (I - gamma P_pi) V = r_pi."""
    g = mdp.gamma if gamma is None else gamma
    S = np.arange(mdp.n_states)
    P_pi = mdp.P[policy, S, :]
    r_pi = (mdp.P[policy, S, :] * mdp.Rm[policy, S, :]).sum(axis=1)
    return np.linalg.solve(np.eye(mdp.n_states) - g * P_pi, r_pi)


def evaluate_policy_iterative(mdp: TabularMDP, policy: np.ndarray, V0: np.ndarray,
                              theta: float = 1e-10, gamma: Optional[float] = None):
    g = mdp.gamma if gamma is None else gamma
    S = np.arange(mdp.n_states)
    P_pi = mdp.P[policy, S, :]
    r_pi = (P_pi * mdp.Rm[policy, S, :]).sum(axis=1)
    V, sweeps = V0.copy(), 0
    while True:
        sweeps += 1
        V_new = r_pi + g * P_pi @ V
        if np.max(np.abs(V_new - V)) < theta:
            return V_new, sweeps
        V = V_new


def policy_iteration(mdp: TabularMDP, initial_policy: Optional[np.ndarray] = None,
                     method: str = "linear", max_iter: int = 1_000,
                     gamma: Optional[float] = None, logger: EventLogger = NULL_LOGGER) -> PIResult:
    """Howard's policy iteration. Starts from an arbitrary policy (all action 0 by
    default), evaluates it, improves greedily, stops when the policy is stable."""
    g = mdp.gamma if gamma is None else gamma
    pi = (np.zeros(mdp.n_states, dtype=int) if initial_policy is None
          else np.asarray(initial_policy, dtype=int).copy())
    V = np.zeros(mdp.n_states)
    pol_hist, val_hist, eval_sweeps = [pi.copy()], [], 0
    for k in range(1, max_iter + 1):
        if method == "linear":
            V = evaluate_policy(mdp, pi, g)
        else:
            V, n = evaluate_policy_iterative(mdp, pi, V, gamma=g)
            eval_sweeps += n
        val_hist.append(V.copy())
        Q = q_values(mdp, V, g)
        new_pi = greedy(Q)
        # keep the current action when it is (within tolerance) still optimal,
        # so PI can never cycle between equally good policies
        keep = Q[pi, np.arange(mdp.n_states)] >= Q.max(axis=0) - TIE_TOL
        new_pi = np.where(keep, pi, new_pi)
        changed = int((new_pi != pi).sum())
        logger.log("mdp", "pi_step", k, {"changed": changed, "V": V.tolist(),
                                          "policy": new_pi.tolist()})
        if changed == 0:
            break
        pi = new_pi
        pol_hist.append(pi.copy())
    # report the canonical greedy policy (same tie-break as VI)
    final = greedy(q_values(mdp, V, g))
    return PIResult(V, final, k, eval_sweeps, pol_hist, val_hist)
