"""Partner B's side of the integrated loop: everything the main loop asks of
the MDP, Q-learning and Bayes' net components, behind four small functions.

    to_mdp_state(world_state, layout) -> State          (shared-schema bucketing)
    HighLevelPolicy(mode).act(state) -> Action           (MDP or Q-learning policy)
    JamBelief.update(motor_hot, congestion_high) -> P(jam)   (per-turn belief update)
    decide_package(evidence, camera_result, downtime_cost, ...) -> decision    (VPI gate)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from bayes.decision import Utilities, analyse, best_action
from bayes.network import C, D, J, M, build_factors, query
from mdp.env import WarehouseEnv
from mdp.solvers import policy_iteration
from mdp.warehouse import WarehouseParams, build_mdp
from rl.qlearning import Optimistic, train
from search.grid_search import WarehouseLayout
from shared.config import get
from shared.schemas import (Action, Congestion, State, WorldState, Zone,
                            battery_bucket, queue_bucket)

CONGESTION_HIGH_CELLS = get("sim.agent.congestion_high_cells")  # config.toml [sim.agent]; this many congested cells counts as HIGH congestion


def zone_of(cell, layout: WarehouseLayout) -> Zone:
    r, c = cell
    dock = layout.charging_cell
    if abs(r - dock[0]) + abs(c - dock[1]) <= 2:
        return Zone.DOCK
    if 2 <= r <= layout.rows - 3 and c >= 3:
        return Zone.PICK
    return Zone.TRANSIT


def congestion_level(ws: WorldState) -> Congestion:
    return Congestion.HIGH if len(ws.congested_cells) >= CONGESTION_HIGH_CELLS else Congestion.LOW


def to_mdp_state(ws: WorldState, layout: WarehouseLayout) -> State:
    """The bridge between the two schema levels (WorldState -> 72-state MDP State)."""
    return State(battery_bucket(ws.battery_kwh, ws.battery_capacity),
                 zone_of(ws.robot_cell, layout),
                 queue_bucket(len(ws.queue)),
                 congestion_level(ws))


class HighLevelPolicy:
    """'mdp': the Policy Iteration optimum.  'q': a Q-learning agent trained only
    through env.step (optimistic init, the Days 3-4 default), greedy at run time."""

    def __init__(self, mode: str = "mdp", seed: int = 0, episodes: Optional[int] = None):
        episodes = get("sim.agent.q_policy_episodes") if episodes is None else episodes
        self.mode = mode
        mdp = build_mdp(WarehouseParams())
        if mode == "mdp":
            pol = policy_iteration(mdp).policy
        elif mode == "q":
            start = WarehouseEnv().reset()
            r = train(WarehouseEnv(seed=seed), mdp.states, mdp.actions, start, episodes, get("rl.steps"),
                      Optimistic(), mdp.gamma, seed=get("rl.agent_seed_offset") + seed)
            pol = r.greedy_policy()
        else:
            raise ValueError(mode)
        self.table: Dict[State, Action] = {s: mdp.actions[pol[i]] for i, s in enumerate(mdp.states)}

    def act(self, s: State) -> Action:
        return self.table[s]


class JamBelief:
    """Per-turn belief update: P(ConveyorJam | today's motor-temperature reading)."""

    def __init__(self):
        self._cache = {}

    def update(self, motor_hot: bool, congestion_high: bool) -> float:
        key = (motor_hot, congestion_high)
        if key not in self._cache:
            self._cache[key] = query(build_factors(congestion_high=congestion_high), J, {M: motor_hot})
        return self._cache[key]


@dataclass
class PackageDecision:
    p_damaged: float
    vpi: float
    inspected: bool
    camera_flag: Optional[bool]
    p_damaged_after: float
    action: str          # "ship" | "discard"
    utility: float       # realized, using the hidden truth
    downtime_paid: float


def decide_package(evidence: Dict[str, bool], camera_result: bool, damaged: bool,
                   downtime_cost: float, congestion_high: bool, mode: str = "vpi") -> PackageDecision:
    """mode 'vpi': inspect only when VPI > downtime cost (the sensing gate).
    'never' / 'always': baselines for the experiment."""
    U = Utilities(downtime_cost=downtime_cost)
    a = analyse(evidence, U, congestion_high=congestion_high)
    inspect = {"vpi": a["inspect"], "never": False, "always": True}[mode]
    if inspect:
        p_after = query(build_factors(congestion_high=congestion_high, with_camera=True), D,
                        {**evidence, C: camera_result})
        action, _, _ = best_action(p_after, U)
    else:
        p_after = a["p_damaged"]
        action = a["act_now"]
    utility = U.u(action, damaged) - (downtime_cost if inspect else 0.0)
    return PackageDecision(a["p_damaged"], a["vpi"], inspect, camera_result if inspect else None,
                           p_after, action, utility, downtime_cost if inspect else 0.0)
