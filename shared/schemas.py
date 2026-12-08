"""Shared State and Action schemas (joint Day 1 milestone).

Both partners import from here and nowhere else. Partner A's search/CSP/game
code and Partner B's MDP/RL/Bayes code talk ONLY through these types, so
either side can change its internals without breaking the other.

Signed off by both partners on 2026-12-07 (see README, "Schema sign-off").
Change only with both partners' agreement.

Option 4: Automated Fulfillment Warehouse and Drone Picker.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Tuple

# ---------------------------------------------------------------------------
# Seed convention: every stochastic component takes an integer seed and builds
# its own numpy Generator with make_rng(seed). Never use the global RNG.
# Difficulty seeds for integrated runs (brief, Section 3):
# ---------------------------------------------------------------------------
# Values live in config.toml [seeds] (defaults: easy 11, medium 22, hard 33).
from shared.config import get as _cfg

DIFFICULTY_SEEDS = dict(_cfg("seeds"))


def make_rng(seed: int):
    import numpy as np

    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Low-level world state (owned by the simulator, read by everyone).
# Partner A's grid search and CSP work at this level.
# ---------------------------------------------------------------------------
Cell = Tuple[int, int]  # (row, col) on the warehouse grid


@dataclass(frozen=True)
class Order:
    order_id: int
    item_cell: Cell
    weight: float
    fragile: bool
    deadline: int  # simulation step by which it must be packed


@dataclass(frozen=True)
class WorldState:
    """Full simulator snapshot at one time step."""

    t: int
    robot_cell: Cell
    battery_kwh: float  # continuous battery level, 0..battery_capacity
    battery_capacity: float
    queue: Tuple[Order, ...] = field(default_factory=tuple)
    congested_cells: Tuple[Cell, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Abstract (MDP) state: the discretized view used by Value/Policy Iteration
# and tabular Q-learning. 4 x 3 x 3 x 2 = 72 states (limit is 150).
# ---------------------------------------------------------------------------
class Battery(IntEnum):
    EMPTY = 0     # stranded: needs rescue/recharge
    LOW = 1
    MEDIUM = 2
    HIGH = 3


class Zone(IntEnum):
    DOCK = 0      # charging dock, far from shelves
    TRANSIT = 1   # main aisles between dock and pick area
    PICK = 2      # shelving area where most order items live


class QueueLevel(IntEnum):
    EMPTY = 0     # no waiting orders
    SHORT = 1     # 1-3 waiting orders
    LONG = 2      # 4+ waiting orders (deadlines at risk)


class Congestion(IntEnum):
    LOW = 0
    HIGH = 1


@dataclass(frozen=True, order=True)
class State:
    battery: Battery
    zone: Zone
    queue: QueueLevel
    congestion: Congestion

    def short(self) -> str:
        return (f"B{int(self.battery)}-{self.zone.name[0]}"
                f"-Q{int(self.queue)}-C{int(self.congestion)}")


class Action(Enum):
    PICK = "pick"              # fetch and deliver one queued order
    REPOSITION = "reposition"  # move one zone closer to the pick area
    RECHARGE = "recharge"      # go to / stay at the dock and charge
    WAIT = "wait"              # stay put, spend almost no energy


ACTIONS: Tuple[Action, ...] = tuple(Action)


# ---------------------------------------------------------------------------
# Mapping between the two levels (used by the integrated main loop on Days 5-6)
# ---------------------------------------------------------------------------
def battery_bucket(battery_kwh: float, capacity: float) -> Battery:
    frac = battery_kwh / capacity
    if frac <= 0.05:
        return Battery.EMPTY
    if frac <= 0.35:
        return Battery.LOW
    if frac <= 0.70:
        return Battery.MEDIUM
    return Battery.HIGH


def queue_bucket(n_orders: int) -> QueueLevel:
    if n_orders == 0:
        return QueueLevel.EMPTY
    if n_orders <= 3:
        return QueueLevel.SHORT
    return QueueLevel.LONG
