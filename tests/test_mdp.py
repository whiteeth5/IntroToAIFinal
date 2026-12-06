"""Component 3 unit tests: model sanity, VI == PI, hand-solved MDP, env.step."""
import numpy as np
import pytest

from mdp.core import TabularMDP
from mdp.env import WarehouseEnv
from mdp.solvers import (evaluate_policy, policy_iteration, q_values,
                         value_iteration)
from mdp.warehouse import STATES, WarehouseParams, build_mdp, outcomes
from shared.schemas import ACTIONS, Action, Battery, Congestion, QueueLevel, State, Zone


@pytest.fixture(scope="module")
def mdp():
    return build_mdp(WarehouseParams())


# ---------------------------------------------------------------- model sanity
def test_state_count_within_limit(mdp):
    assert mdp.n_states == 72 <= 150
    assert len(set(STATES)) == len(STATES)


def test_rows_sum_to_one_and_every_state_has_action(mdp):
    mdp.validate()
    for s in STATES:
        for a in ACTIONS:
            assert abs(sum(p for p, _, _ in outcomes(s, a, WarehouseParams())) - 1) < 1e-12
            assert len(mdp.T(s, a)) >= 1


def test_reward_magnitudes_reasonable(mdp):
    # keep scales within ~2 orders of magnitude (plan pitfall)
    nz = np.abs(mdp.Rm[mdp.P > 0])
    assert nz.max() <= 30


# ------------------------------------------------------------- VI vs PI
@pytest.mark.parametrize("gamma", [0.5, 0.9, 0.95, 0.99])
def test_vi_and_pi_agree(gamma):
    m = build_mdp(WarehouseParams(gamma=gamma))
    vi = value_iteration(m, theta=1e-9, keep_history=False)
    pi = policy_iteration(m)
    assert (vi.policy == pi.policy).all()
    assert np.allclose(vi.V, pi.V, atol=1e-6)


def test_iterative_pi_matches_linear_pi(mdp):
    a = policy_iteration(mdp, method="linear")
    b = policy_iteration(mdp, method="iterative")
    assert (a.policy == b.policy).all()
    assert np.allclose(a.V, b.V, atol=1e-6)


def test_vi_values_satisfy_bellman(mdp):
    vi = value_iteration(mdp, theta=1e-10, keep_history=False)
    assert np.allclose(q_values(mdp, vi.V).max(axis=0), vi.V, atol=1e-8)


def test_vi_history_recorded(mdp):
    vi = value_iteration(mdp, theta=1e-6)
    assert len(vi.history) == vi.iterations + 1
    assert vi.deltas[-1] < 1e-6 <= vi.deltas[-2]


def test_pi_from_any_start_converges_to_same_policy(mdp):
    ref = policy_iteration(mdp).policy
    rng = np.random.default_rng(0)
    for _ in range(3):
        start = rng.integers(0, mdp.n_actions, mdp.n_states)
        assert (policy_iteration(mdp, initial_policy=start).policy == ref).all()


# ---------------------------------------------------- hand-solvable MDP
def tiny_mdp(gamma=0.9):
    """Two states, two actions.

    s0: 'stay' -> s0, reward 1.    'go' -> s1 w.p. 1, reward 0.
    s1: 'stay' -> s1, reward 2.    'go' -> s0 w.p. 1, reward 0.
    By hand (gamma = 0.9):
        V(s1) = 2 / (1 - 0.9) = 20          (stay forever in s1)
        V(s0) = max(1 + 0.9 V(s0), 0 + 0.9 * 20)
              stay forever: 10; go: 18  -> V(s0) = 18, pi(s0) = go
    """
    S, A = ["s0", "s1"], ["stay", "go"]

    def out(s, a):
        if s == "s0":
            return [(1.0, "s0", 1.0)] if a == "stay" else [(1.0, "s1", 0.0)]
        return [(1.0, "s1", 2.0)] if a == "stay" else [(1.0, "s0", 0.0)]

    return TabularMDP.from_outcomes(S, A, out, gamma)


def test_hand_solved_tiny_mdp():
    m = tiny_mdp()
    m.validate()
    for solve in (lambda: value_iteration(m, theta=1e-10), lambda: policy_iteration(m)):
        r = solve()
        assert np.allclose(r.V, [18.0, 20.0], atol=1e-6)
        assert [m.actions[a] for a in r.policy] == ["go", "stay"]


def test_hand_solved_stochastic_mdp():
    """One state, two actions: 'safe' gives 1; 'risky' gives 3 w.p. 0.5 else 0
    (expected 1.5). gamma = 0.5 -> V = 1.5 / 0.5 = 3, pi = risky."""
    m = TabularMDP.from_outcomes(
        ["s"], ["safe", "risky"],
        lambda s, a: [(1.0, "s", 1.0)] if a == "safe" else [(0.5, "s", 3.0), (0.5, "s", 0.0)],
        0.5)
    assert np.isclose(m.R("s", "risky", "s"), 1.5)  # merged expected reward
    pi = policy_iteration(m)
    assert np.isclose(pi.V[0], 3.0) and m.actions[pi.policy[0]] == "risky"
    assert np.isclose(evaluate_policy(m, np.array([0]))[0], 2.0)


# ------------------------------------------------------------ domain checks
def test_policy_is_sensible(mdp):
    pol = policy_iteration(mdp).policy
    act = lambda s: mdp.actions[pol[mdp.s_index[s]]]
    # full battery, in the pick zone, orders waiting, clear aisles: pick
    assert act(State(Battery.HIGH, Zone.PICK, QueueLevel.SHORT, Congestion.LOW)) == Action.PICK
    # low battery: go recharge
    assert act(State(Battery.LOW, Zone.PICK, QueueLevel.SHORT, Congestion.LOW)) == Action.RECHARGE
    # stranded at the dock: recharge
    assert act(State(Battery.EMPTY, Zone.DOCK, QueueLevel.SHORT, Congestion.LOW)) == Action.RECHARGE


# ---------------------------------------------------------------- env.step
def test_env_step_matches_model_frequencies(mdp):
    env = WarehouseEnv(seed=123)
    s = State(Battery.MEDIUM, Zone.PICK, QueueLevel.SHORT, Congestion.LOW)
    n, counts, rsum = 20000, np.zeros(mdp.n_states), 0.0
    for _ in range(n):
        s2, r = env.step(s, Action.PICK)
        counts[mdp.s_index[s2]] += 1
        rsum += r
    ai, si = mdp.a_index[Action.PICK], mdp.s_index[s]
    assert np.abs(counts / n - mdp.P[ai, si]).max() < 0.02
    assert abs(rsum / n - mdp.expected_reward()[ai, si]) < 0.15


def test_env_is_reproducible():
    s = State(Battery.HIGH, Zone.DOCK, QueueLevel.EMPTY, Congestion.LOW)
    a, b = WarehouseEnv(seed=7), WarehouseEnv(seed=7)
    for act in [Action.PICK, Action.WAIT, Action.REPOSITION] * 10:
        assert a.step(s, act) == b.step(s, act)


# ------------------------------------------------------- battery-died event
def test_battery_died_is_one_event_with_same_step_tow():
    p = WarehouseParams()
    s = State(Battery.LOW, Zone.PICK, QueueLevel.SHORT, Congestion.LOW)
    died = [(pr, s2, r) for pr, s2, r in outcomes(s, Action.PICK, p) if s2.battery == Battery.EMPTY]
    assert died, "PICK at LOW battery should be able to run the battery out"
    for _, s2, r in died:
        assert s2.zone == Zone.DOCK                      # towed in the same step
        assert r == pytest.approx(-p.move_cost - p.backlog_cost - p.battery_died_penalty)


def test_empty_away_from_dock_is_unreachable(mdp):
    away = [mdp.s_index[s] for s in STATES if s.battery == Battery.EMPTY and s.zone != Zone.DOCK]
    assert mdp.P[:, :, away].sum() == 0
