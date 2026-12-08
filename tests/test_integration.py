"""Days 5-6: the integrated loop exercises all five components and is reproducible."""
import pytest

from search.grid_search import build_warehouse
from shared.schemas import Battery, Congestion, QueueLevel, WorldState, Zone
from sim.episode import RunConfig, run_episode
from sim.partner_b import HighLevelPolicy, to_mdp_state

MDP_POLICY = HighLevelPolicy("mdp")


@pytest.fixture(scope="module")
def runs():
    return {d: run_episode(RunConfig(difficulty=d), policy=MDP_POLICY) for d in ("easy", "medium", "hard")}


@pytest.mark.parametrize("d", ["easy", "medium", "hard"])
def test_all_five_components_run_in_one_episode(runs, d):
    r = runs[d]
    assert r.astar_calls > 0                    # search
    assert r.csp_calls > 0                      # CSP
    assert r.game_calls > 0                     # game tree
    assert r.policy_decisions > 0               # MDP policy
    assert r.packages_shipped + r.packages_discarded > 0   # Bayes' net + VPI gate


def test_mdp_policy_never_runs_the_battery_out(runs):
    assert all(r.battery_deaths == 0 and r.safety_overrides == 0 for r in runs.values())


def test_runs_are_reproducible():
    a = run_episode(RunConfig(difficulty="medium"), policy=MDP_POLICY)
    b = run_episode(RunConfig(difficulty="medium"), policy=MDP_POLICY)
    assert a.utility_by_turn == b.utility_by_turn and a.actions == b.actions


def test_inspection_modes():
    always = run_episode(RunConfig(difficulty="easy", inspection="always"), policy=MDP_POLICY)
    never = run_episode(RunConfig(difficulty="easy", inspection="never"), policy=MDP_POLICY)
    assert always.packages_inspected == always.packages_shipped + always.packages_discarded
    assert never.packages_inspected == 0 and never.downtime_paid == 0


def test_world_to_mdp_state_bucketing():
    layout = build_warehouse("easy")
    ws = WorldState(t=0, robot_cell=layout.charging_cell, battery_kwh=6.0, battery_capacity=6.0,
                    queue=(), congested_cells=())
    s0 = to_mdp_state(ws, layout)
    assert (s0.battery, s0.zone, s0.queue, s0.congestion) == \
        (Battery.HIGH, Zone.DOCK, QueueLevel.EMPTY, Congestion.LOW)
    s = to_mdp_state(WorldState(t=0, robot_cell=(7, 7), battery_kwh=1.0, battery_capacity=6.0,
                                queue=(), congested_cells=((1, 1), (2, 2))), layout)
    assert (s.battery, s.zone, s.congestion) == (Battery.LOW, Zone.PICK, Congestion.HIGH)


def test_minimax_does_not_freeze_in_one_way_corridor():
    # Regression: a single adversarial congestion cell in the one-way column used to
    # score every move -50, so alpha-beta chose to stand still forever.
    from game.warehouse_games import WarehouseGameSolver
    layout = build_warehouse("medium")
    solver = WarehouseGameSolver(layout, seed=22)
    start = (layout.rows - 1, 2)
    world = WorldState(t=0, robot_cell=start, battery_kwh=9.0, battery_capacity=10.0,
                       congested_cells=())
    move, _, _ = solver.minimax_alpha_beta(world, (13, 8), depth=2)
    assert move is not None and tuple(move) != start
