"""Component 4 unit tests: Q-learning learns from interaction only."""
import ast
from pathlib import Path

import numpy as np

from mdp.core import TabularMDP
from mdp.env import WarehouseEnv
from mdp.solvers import policy_iteration
from mdp.warehouse import build_mdp
from rl.compare import compare_policies
from rl.qlearning import EpsilonDecay, Optimistic, train


class StepOnlyEnv:
    """Wraps a TabularMDP behind step() only, so the learner can't peek at P/R."""

    def __init__(self, mdp: TabularMDP, seed: int):
        self._mdp, self._rng = mdp, np.random.default_rng(seed)

    def step(self, s, a):
        m = self._mdp
        si, ai = m.s_index[s], m.a_index[a]
        j = self._rng.choice(m.n_states, p=m.P[ai, si])
        return m.states[j], float(m.Rm[ai, si, j])


def tiny():
    def out(s, a):
        if s == "s0":
            return [(1.0, "s0", 1.0)] if a == "stay" else [(1.0, "s1", 0.0)]
        return [(1.0, "s1", 2.0)] if a == "stay" else [(1.0, "s0", 0.0)]
    return TabularMDP.from_outcomes(["s0", "s1"], ["stay", "go"], out, 0.9)


def test_learner_module_never_imports_the_model():
    src = Path("rl/qlearning.py").read_text()
    imported = {n.module for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom)}
    assert not any(m and m.startswith("mdp") for m in imported)


def test_q_learning_solves_hand_solved_mdp():
    m = tiny()
    for strat in (EpsilonDecay(), Optimistic(q_init=25.0)):
        r = train(StepOnlyEnv(m, 0), m.states, m.actions, "s0", 300, 30, strat, 0.9, seed=1)
        assert [m.actions[a] for a in r.greedy_policy()] == ["go", "stay"]
        assert np.allclose(r.Q.max(axis=1), [18.0, 20.0], atol=1.0)


def test_training_is_reproducible():
    m = build_mdp()
    start = WarehouseEnv().reset()
    runs = [train(WarehouseEnv(seed=3), m.states, m.actions, start, 50, 50, EpsilonDecay(),
                  0.95, seed=4) for _ in range(2)]
    assert np.array_equal(runs[0].Q, runs[1].Q)
    assert runs[0].episode_returns == runs[1].episode_returns


def test_warehouse_q_learning_gets_close_to_optimum():
    m = build_mdp()
    opt = policy_iteration(m)
    start = WarehouseEnv().reset()
    r = train(WarehouseEnv(seed=0), m.states, m.actions, start, 1500, 50, EpsilonDecay(),
              0.95, seed=100)
    c = compare_policies(m, r.greedy_policy(), opt.policy, opt.V, m.s_index[start], r.visits)
    assert c["agree_strict_visited"] >= 0.8
    assert c["value_gap_start"] < 1.0
