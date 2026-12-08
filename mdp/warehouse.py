"""Option 4 robot-management MDP: (battery, zone, queue, congestion).

4 battery x 3 zones x 3 queue levels x 2 congestion = 72 states, 4 actions.

One step = one decision for the drone picker. Within a step, in order:
  1. the action's effect (battery drain/charge, movement, order completion),
  2. new orders may arrive (queue +1 level with p_arrival),
  3. aisle congestion flips according to a 2-state Markov chain.
All three parts are independent, so each outcome's probability is a product.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from typing import List, Tuple

from shared.config import config_defaults
from shared.schemas import (ACTIONS, Action, Battery, Congestion, QueueLevel,
                            State, Zone)

from .core import TabularMDP


@dataclass(frozen=True)
@config_defaults("mdp")   # values: config.toml [mdp]
class WarehouseParams:
    gamma: float = 0.95
    # dynamics
    p_arrival: float = 0.35          # a new order arrives this step
    p_congest: float = 0.20          # LOW -> HIGH congestion
    p_clear: float = 0.40            # HIGH -> LOW congestion
    pick_success_dock: float = 0.30  # chance a PICK finishes an order, by zone
    pick_success_transit: float = 0.60
    pick_success_pick: float = 0.90
    congestion_factor: float = 0.60  # success multiplier when aisles are congested
    drain_pick: float = 0.60         # chance a PICK drops battery one level
    drain_pick_congested: float = 0.80
    drain_reposition: float = 0.40
    drain_wait: float = 0.05
    charge_rate: float = 0.90        # chance RECHARGE at the dock adds one level
    # rewards
    order_reward: float = 10.0       # order delivered on time
    late_order_reward: float = 4.0   # delivered while the queue was LONG (late)
    backlog_cost: float = 1.0        # per queue level per step (idle orders)
    move_cost: float = 0.5           # energy/time of PICK or REPOSITION
    recharge_cost: float = 0.5       # dock time while charging
    battery_died_penalty: float = 25.0  # battery hits EMPTY away from the dock:
                                        # order lost + rescue tow back to the dock, one event


STATES: List[State] = [State(b, z, q, c) for b, z, q, c in
                       itertools.product(Battery, Zone, QueueLevel, Congestion)]

Outcome = Tuple[float, State, float]


def _action_effects(s: State, a: Action, p: WarehouseParams):
    """Yield (prob, battery', zone', completed_order, reward) for step 1."""
    b, z, q, c = s.battery, s.zone, s.queue, s.congestion

    # --- battery EMPTY: the drone can't fly ----------------------------------
    if b == Battery.EMPTY:
        if z != Zone.DOCK:
            # Not reachable by transitions (a drone that dies away from the dock
            # is towed in the same step, see drained()). Kept so every state has
            # actions, e.g. if the simulator starts here: tow it home. Trying to
            # fly also wastes a move.
            extra = p.move_cost if a in (Action.PICK, Action.REPOSITION) else 0.0
            yield 1.0, b, Zone.DOCK, False, -p.battery_died_penalty - extra
        elif a == Action.RECHARGE:
            yield p.charge_rate, Battery.LOW, z, False, -p.recharge_cost
            yield 1 - p.charge_rate, b, z, False, -p.recharge_cost
        elif a == Action.WAIT:
            yield 1.0, b, z, False, 0.0
        else:
            # PICK / REPOSITION at the dock with no charge: the flight fails
            yield 1.0, b, z, False, -p.move_cost
        return

    def drained(prob_drain, zone_after, completed, reward):
        # Drain one level with prob_drain. Hitting EMPTY away from the dock is a
        # single "battery died" event: the order is lost and the drone is towed
        # back to the dock in the same step. Hitting EMPTY at the dock (only
        # possible with WAIT) needs no tow and has no penalty.
        nb = Battery(b - 1)
        if nb == Battery.EMPTY and zone_after != Zone.DOCK:
            yield prob_drain, nb, Zone.DOCK, False, reward - p.battery_died_penalty
        elif nb == Battery.EMPTY:
            yield prob_drain, nb, zone_after, False, reward
        else:
            yield prob_drain, nb, zone_after, completed, reward
        yield 1 - prob_drain, b, zone_after, completed, reward

    if a == Action.PICK:
        if q == QueueLevel.EMPTY:
            # nothing to pick: wasted flight
            yield from drained(p.drain_reposition, z, False, -p.move_cost)
            return
        succ = {Zone.DOCK: p.pick_success_dock, Zone.TRANSIT: p.pick_success_transit,
                Zone.PICK: p.pick_success_pick}[z]
        if c == Congestion.HIGH:
            succ *= p.congestion_factor
        drain = p.drain_pick_congested if c == Congestion.HIGH else p.drain_pick
        # picking takes the drone to the pick area
        for ok, p_ok in ((True, succ), (False, 1 - succ)):
            for prob, nb, nz, done, r in drained(drain, Zone.PICK, ok, -p.move_cost):
                yield p_ok * prob, nb, nz, done, r
    elif a == Action.REPOSITION:
        nz = Zone(min(z + 1, Zone.PICK))
        yield from drained(p.drain_reposition, nz, False, -p.move_cost)
    elif a == Action.RECHARGE:
        if z == Zone.DOCK:
            nb = Battery(min(b + 1, Battery.HIGH))
            yield p.charge_rate, nb, z, False, -p.recharge_cost
            yield 1 - p.charge_rate, b, z, False, -p.recharge_cost
        else:
            # fly back to the dock this step (gliding, no drain); charge next step
            yield 1.0, b, Zone.DOCK, False, -p.recharge_cost
    elif a == Action.WAIT:
        yield from drained(p.drain_wait, z, False, 0.0)
    else:  # pragma: no cover
        raise ValueError(a)


def outcomes(s: State, a: Action, p: WarehouseParams) -> List[Outcome]:
    """All raw outcomes (prob, s', reward) of taking a in s. Probabilities sum to 1."""
    out: List[Outcome] = []
    backlog = -p.backlog_cost * int(s.queue)
    for p1, nb, nz, completed, r1 in _action_effects(s, a, p):
        q1 = s.queue
        r = r1 + backlog
        if completed:
            r += p.late_order_reward if s.queue == QueueLevel.LONG else p.order_reward
            q1 = QueueLevel(q1 - 1)
        for arrived, p2 in ((True, p.p_arrival), (False, 1 - p.p_arrival)):
            q2 = QueueLevel(min(q1 + 1, QueueLevel.LONG)) if arrived else q1
            if s.congestion == Congestion.LOW:
                cong = ((Congestion.HIGH, p.p_congest), (Congestion.LOW, 1 - p.p_congest))
            else:
                cong = ((Congestion.LOW, p.p_clear), (Congestion.HIGH, 1 - p.p_clear))
            for nc, p3 in cong:
                prob = p1 * p2 * p3
                if prob > 0:
                    out.append((prob, State(nb, nz, q2, nc), r))
    return out


def build_mdp(params: WarehouseParams = WarehouseParams()) -> TabularMDP:
    return TabularMDP.from_outcomes(STATES, ACTIONS, lambda s, a: outcomes(s, a, params),
                                    params.gamma)


def with_params(params: WarehouseParams, **changes) -> WarehouseParams:
    return replace(params, **changes)
