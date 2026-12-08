"""The integrated episode loop: all five components every run (Days 5-6).

Each turn the agent, in this order:
  1. Updates beliefs       - P(ConveyorJam | motor-temperature reading)      [Bayes' net, B]
  2. Solves assignment     - packs newly arrived orders into totes (CSP)      [CSP, A]
  3. Selects a high-level action from the MDP / Q-learning policy             [MDP / RL, B]
  4. Plans movement with A* toward that action's target cell                  [search, A]
  5. Reacts to the environment with the game tree when congestion is near     [games, A]
  6. On each delivered package, decides via VPI whether to pay for the camera [VPI, B]

Every step is logged through the shared EventLogger, so the visualization can
replay a run from its log.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, replace
from typing import Dict, Iterator, List, Optional

from bayes.network import B, C, D, M, R, W, CPTs, sample_evidence
from csp.tote_csp import TotePackingCSP, ToteSlot
from game.warehouse_games import WarehouseGameSolver
from search.grid_search import astar_search
from shared.config import config_defaults, get
from shared.logging_hooks import EventLogger, NULL_LOGGER
from shared.schemas import DIFFICULTY_SEEDS, Action, Battery, Cell, Order, make_rng

from .partner_b import (HighLevelPolicy, JamBelief, congestion_level, decide_package,
                        to_mdp_state)
from .world import World, WorldConfig, shelf_cells

# rewards (same scale as the MDP), from config.toml [sim.rewards]
ON_TIME_REWARD = get("sim.rewards.on_time")
LATE_REWARD = get("sim.rewards.late")
BATTERY_DIED_PENALTY = get("sim.rewards.battery_died_penalty")


@dataclass
@config_defaults("sim.run")   # values: config.toml [sim.run]
class RunConfig:
    difficulty: str = "easy"
    policy: str = "mdp"            # "mdp" | "q"
    inspection: str = "vpi"        # "vpi" | "never" | "always"
    downtime_cost: float = 5.0
    game: str = "expectimax"       # "expectimax" | "alphabeta"
    game_depth: int = 2
    game_radius: int = 2           # use the game tree when congestion is this close
    seed: Optional[int] = None     # defaults to the difficulty seed


@dataclass
class RunResult:
    config: dict
    net_utility: float = 0.0
    utility_by_turn: List[float] = field(default_factory=list)
    delivered_on_time: int = 0
    delivered_late: int = 0
    undelivered: int = 0
    packages_shipped: int = 0
    packages_discarded: int = 0
    packages_inspected: int = 0
    damaged_shipped: int = 0
    good_discarded: int = 0
    package_utility: float = 0.0
    downtime_paid: float = 0.0
    battery_deaths: int = 0
    recharge_turns: int = 0
    actions: Dict[str, int] = field(default_factory=dict)
    astar_calls: int = 0
    astar_nodes_expanded: int = 0
    game_calls: int = 0
    game_nodes: int = 0
    game_pruned: int = 0
    csp_calls: int = 0
    csp_solved: int = 0
    csp_backtracks: int = 0
    csp_excluded_orders: int = 0
    policy_decisions: int = 0
    safety_overrides: int = 0
    runtime_s: float = 0.0


TOTE_SLOTS = [ToteSlot(f"T{i}", "drone-1", get("sim.agent.tote_max_weight"), get("sim.agent.tote_max_items"))
              for i in range(1, get("sim.agent.totes") + 1)]


def solve_totes(world: World, logger: EventLogger, res: RunResult) -> Dict[int, str]:
    """CSP over all pending orders. Partner A's CSP compares the round trip with
    `order.deadline` as a time budget, so deadlines are passed as time remaining.
    Orders that can no longer make their deadline are left out (logged) so the
    rest can still be packed."""
    orders = [replace(o, deadline=o.deadline - world.t) for o in world.pending.values()]
    if not orders:
        return {}
    probe = TotePackingCSP(world.layout, orders, TOTE_SLOTS, current_step=world.t,
                           max_items_per_picker=99)
    feasible = [o for o in orders if probe.domains[o.order_id]]
    excluded = [o.order_id for o in orders if not probe.domains[o.order_id]]
    res.csp_excluded_orders += len(excluded)
    if excluded:
        logger.log("loop", "csp_excluded_late_orders", world.t, {"orders": excluded})
    if not feasible:
        return {}
    csp = TotePackingCSP(world.layout, feasible, TOTE_SLOTS, current_step=world.t,
                         max_items_per_picker=99, logger=logger)
    sol = csp.solve()
    res.csp_calls += 1
    res.csp_backtracks += csp.stats["backtracks"]
    if sol is not None:
        res.csp_solved += 1
    return sol or {}


def _nearest(cells, frm):
    return min(cells, key=lambda c: (abs(c[0] - frm[0]) + abs(c[1] - frm[1]), c))


def run_episode(cfg: RunConfig, logger: EventLogger = NULL_LOGGER,
                policy: Optional[HighLevelPolicy] = None) -> RunResult:
    t0 = time.perf_counter()
    res = RunResult(config=asdict(cfg))
    for _ in iter_episode(cfg, logger, policy, res):
        pass
    res.runtime_s = time.perf_counter() - t0
    return res


def iter_episode(cfg: RunConfig, logger: EventLogger = NULL_LOGGER,
                 policy: Optional[HighLevelPolicy] = None,
                 res: Optional[RunResult] = None) -> Iterator[dict]:
    """The episode loop as a generator: yields one frame (a plain dict describing
    what every component did) per turn, so the visualization can step it live.
    `res` is filled in as the episode runs; run_episode just drains this."""
    seed = cfg.seed if cfg.seed is not None else DIFFICULTY_SEEDS[cfg.difficulty]
    world = World(WorldConfig(difficulty=cfg.difficulty), seed=seed)
    layout = world.layout
    policy = policy or HighLevelPolicy(cfg.policy)
    belief = JamBelief()
    game = WarehouseGameSolver(layout, seed=seed, logger=logger)
    sensor_rng = make_rng(seed + 2)      # package sensors and motor readings
    if res is None:
        res = RunResult(config=asdict(cfg))
    shelves = shelf_cells(layout)
    cpts = CPTs()

    totes: Dict[int, str] = {}           # order id -> tote, from the latest CSP solve
    trip_tote: Optional[str] = None      # the tote the drone is currently filling
    action: Optional[Action] = None
    last_key = None
    done = False

    def tote_of(oid: int) -> str:
        return totes.get(oid, f"solo-{oid}")   # orders the CSP left out travel alone

    def next_pickup() -> Optional[Order]:
        """Next order for the current trip: nearest pending order in the trip's tote."""
        nonlocal trip_tote
        if len(world.carrying) >= 4:
            return None
        if trip_tote is None and not world.carrying and world.pending:
            first = min(world.pending.values(), key=lambda o: (o.order_id not in totes, o.deadline))
            trip_tote = tote_of(first.order_id)
        cands = [o for o in world.pending.values() if tote_of(o.order_id) == trip_tote]
        return _nearest_order(cands, world.robot) if cands else None

    totes.update(solve_totes(world, logger, res))
    for _ in range(world.cfg.horizon):
        ws = world.snapshot()
        reward = 0.0
        frame = {"t": world.t, "robot_before": world.robot, "path": [], "game": None,
                 "packages": [], "decided": False, "override": False, "died": False,
                 "picked": None}
        cong_high = congestion_level(ws).name == "HIGH"

        # 1. belief update: this turn's motor reading -> P(conveyor jam)
        p_jam_true = cpts.p_jam_high_congestion if cong_high else cpts.p_jam_low_congestion
        jam = sensor_rng.random() < p_jam_true
        motor_hot = sensor_rng.random() < (cpts.p_motor_hot_jam if jam else cpts.p_motor_hot_ok)
        p_jam = belief.update(motor_hot, cong_high)
        frame.update(motor_hot=motor_hot, p_jam=p_jam, congestion_high=cong_high)
        logger.log("bayes", "jam_belief", world.t, {"motor_hot": motor_hot, "p_jam": p_jam})

        # 3. high-level action from the MDP / Q policy.
        # Re-queried only at decision points: the current action finished, or the
        # battery or queue bucket changed. Congestion flicker alone does not
        # re-decide (the game tree handles local congestion); otherwise the drone
        # oscillates between PICK and RECHARGE in the middle of an aisle.
        s = to_mdp_state(ws, layout)
        key = (s.battery, s.queue)
        charging = action == Action.RECHARGE and world.robot == layout.charging_cell
        if action is None or done or (key != last_key and not charging):
            action = policy.act(s)
            res.policy_decisions += 1
            frame["decided"] = True
            logger.log("mdp", "decision", world.t, {"state": s.short(), "action": action.value,
                                                     "policy": cfg.policy})
        last_key, done = key, False
        if s.battery == Battery.EMPTY and action != Action.RECHARGE:
            # Safety override: a drone in the EMPTY bucket always heads to the dock
            # and charges. The MDP policy already says RECHARGE in every reachable
            # EMPTY state; a Q-policy may not, if it rarely visited them in training
            # (EMPTY near the dock is reached only by the integrated loop's real
            # battery drain). Counted, so the report can show it.
            logger.log("loop", "safety_override", world.t, {"state": s.short(), "policy_action": action.value})
            res.safety_overrides += 1
            frame["override"] = True
            action = Action.RECHARGE
        res.actions[action.value] = res.actions.get(action.value, 0) + 1

        # target cell for the action
        target: Cell = world.robot
        pickup: Optional[Order] = None
        if action == Action.RECHARGE:
            # drop off anything carried at the packing station (next to the dock) first
            target = layout.packing_cell if world.carrying else layout.charging_cell
        elif action in (Action.PICK, Action.REPOSITION):
            pickup = next_pickup()
            if pickup is not None:
                target = pickup.item_cell
            elif world.carrying:
                target = layout.packing_cell
            elif action == Action.REPOSITION:
                target = _nearest(shelves, (layout.rows // 2, layout.cols // 2))

        # 4. A* path, 5. game tree when congestion is close
        nxt = world.robot
        if target != world.robot:
            path, m = astar_search(layout, world.robot, target, congested=set(world.congested),
                                   logger=logger, step=world.t)
            res.astar_calls += 1
            res.astar_nodes_expanded += m["nodes_expanded"]
            frame["path"] = list(path)
            if len(path) > 1:
                nxt = path[1]
            near = any(abs(c[0] - world.robot[0]) + abs(c[1] - world.robot[1]) <= cfg.game_radius
                       for c in world.congested)
            if near:
                solve = game.expectimax if cfg.game == "expectimax" else game.minimax_alpha_beta
                move, _, info = solve(ws, target, depth=cfg.game_depth)
                res.game_calls += 1
                res.game_nodes += info["nodes_evaluated"]
                res.game_pruned += info.get("pruned_branches", 0)
                if move is not None:
                    nxt = tuple(move)
                frame["game"] = {"algorithm": cfg.game, "move": nxt,
                                 "astar_move": path[1] if len(path) > 1 else None,
                                 "nodes": info["nodes_evaluated"],
                                 "pruned": info.get("pruned_branches", 0)}
        world.move(nxt)

        if action == Action.RECHARGE and world.robot == layout.charging_cell:
            world.charge()
            res.recharge_turns += 1
            done = world.battery >= world.cfg.battery_capacity - 1e-9
        elif action != Action.RECHARGE and world.robot == target:
            done = True

        # pick up
        if pickup is not None and world.robot == pickup.item_cell:
            world.carrying.append(world.pending.pop(pickup.order_id))
            frame["picked"] = pickup.order_id
            logger.log("loop", "picked", world.t, {"order": pickup.order_id, "tote": trip_tote,
                                                   "carrying": len(world.carrying)})

        # deliver the trip -> 6. VPI gate on each package
        if world.carrying and world.robot == layout.packing_cell:
            for o in world.carrying:
                on_time = world.t <= o.deadline
                reward += ON_TIME_REWARD if on_time else LATE_REWARD
                res.delivered_on_time += on_time
                res.delivered_late += not on_time
                truth = sample_evidence(sensor_rng, cpts, congestion_high=cong_high)
                evidence = {k: truth[k] for k in (R, W, B, M)}
                dec = decide_package(evidence, truth[C], truth[D], cfg.downtime_cost, cong_high,
                                     mode=cfg.inspection)
                reward += dec.utility
                res.package_utility += dec.utility
                res.downtime_paid += dec.downtime_paid
                res.packages_inspected += dec.inspected
                res.packages_shipped += dec.action == "ship"
                res.packages_discarded += dec.action == "discard"
                res.damaged_shipped += dec.action == "ship" and truth[D]
                res.good_discarded += dec.action == "discard" and not truth[D]
                frame["packages"].append({"order": o.order_id, "on_time": on_time,
                                          "evidence": evidence, "damaged": truth[D],
                                          **asdict(dec)})
                logger.log("loop", "package", world.t, {
                    "order": o.order_id, "tote": tote_of(o.order_id), "on_time": on_time,
                    "evidence": evidence, "damaged": truth[D], **asdict(dec)})
            world.carrying = []
            trip_tote = None

        # battery died away from the dock: one event, towed in the same turn
        if world.battery <= 1e-9 and world.robot != layout.charging_cell:
            reward -= BATTERY_DIED_PENALTY
            res.battery_deaths += 1
            for o in world.carrying:                 # carried orders go back to the queue
                world.pending[o.order_id] = o
            world.carrying = []
            trip_tote = None
            world.tow_to_dock()
            done = True
            frame["died"] = True
            logger.log("loop", "battery_died", world.t, {})

        res.net_utility += reward
        res.utility_by_turn.append(res.net_utility)
        logger.log("loop", "turn", world.t, {"state": s.short(), "action": action.value,
                                             "target": target, "robot": world.robot,
                                             "battery_kwh": round(world.battery, 3),
                                             "carrying": [o.order_id for o in world.carrying],
                                             "reward": reward, "net_utility": res.net_utility})

        frame.update(state=s.short(), action=action.value, target=target, robot=world.robot,
                     battery=world.battery, battery_capacity=world.cfg.battery_capacity,
                     congested=sorted(world.congested), reward=reward,
                     net_utility=res.net_utility, trip_tote=trip_tote,
                     carrying=[o.order_id for o in world.carrying],
                     pending=[{"id": o.order_id, "cell": o.item_cell, "deadline": o.deadline,
                               "tote": tote_of(o.order_id)} for o in world.pending.values()],
                     delivered_on_time=res.delivered_on_time, delivered_late=res.delivered_late,
                     total_orders=world.total_orders, csp_solved=None)

        # 2. newly arrived orders -> CSP packs every pending order into totes
        if world.advance():
            before = res.csp_excluded_orders
            new_totes = solve_totes(world, logger, res)
            totes.update(new_totes)
            frame["csp_solved"] = {"t": world.t, "assignment": dict(new_totes),
                                   "excluded": res.csp_excluded_orders - before}
        res.undelivered = len(world.pending) + len(world.carrying)
        yield frame


def _nearest_order(orders, frm):
    return min(orders, key=lambda o: (abs(o.item_cell[0] - frm[0]) + abs(o.item_cell[1] - frm[1]),
                                      o.order_id))
