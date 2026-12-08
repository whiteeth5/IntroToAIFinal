"""The warehouse simulator used by the integrated episode loop (Days 5-6).

One drone on Partner A's 15x15 grid (`search.grid_search.build_warehouse`):
shelf blocks, a one-way aisle, a packing station and a charging dock. Orders
arrive in seeded bursts; aisle cells become congested and clear at random.

The simulator owns the ground truth. The agent only sees `WorldState`
snapshots (the shared schema) plus sensor readings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from shared.config import config_defaults
from search.grid_search import WarehouseLayout, build_warehouse
from shared.schemas import DIFFICULTY_SEEDS, Cell, Order, WorldState, make_rng


@dataclass(frozen=True)
@config_defaults("sim.world")   # values: config.toml [sim.world]
class WorldConfig:
    difficulty: str = "easy"
    horizon: int = 300                 # turns per episode
    battery_capacity: float = 6.0      # kWh (about 120 moves)
    move_drain: float = 0.05           # kWh per cell moved (same as Partner A's game model)
    idle_drain: float = 0.01           # kWh per turn standing still
    charge_rate: float = 0.60          # kWh per turn at the dock
    # per-difficulty settings (easy, medium, hard)
    n_orders: Tuple[int, int, int] = (8, 12, 15)
    n_bursts: Tuple[int, int, int] = (3, 4, 5)
    deadline_slack: Tuple[Tuple[int, int], ...] = ((90, 150), (70, 130), (55, 110))
    p_congest: Tuple[float, float, float] = (0.10, 0.20, 0.30)  # chance a new cell congests per turn
    p_clear: float = 0.25              # chance each congested cell clears per turn
    max_congested: int = 4

    @property
    def level(self) -> int:
        return {"easy": 0, "medium": 1, "hard": 2}[self.difficulty]


@dataclass
class Burst:
    t: int
    orders: List[Order]


def free_cells(layout: WarehouseLayout) -> List[Cell]:
    bad = set(layout.blocked_cells) | {layout.packing_cell, layout.charging_cell}
    return [(r, c) for r in range(layout.rows) for c in range(layout.cols) if (r, c) not in bad]


def shelf_cells(layout: WarehouseLayout) -> List[Cell]:
    """Free cells next to a shelf block (where items are picked)."""
    out = []
    for cell in free_cells(layout):
        r, c = cell
        if c < 3 or cell in layout.one_way_edges:
            continue
        if any((r + dr, c + dc) in layout.blocked_cells
               for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))):
            out.append(cell)
    return out


def generate_orders(cfg: WorldConfig, layout: WarehouseLayout, rng) -> List[Burst]:
    """Seeded order bursts: n orders split over a few arrival times."""
    k = cfg.level
    n, n_bursts = cfg.n_orders[k], cfg.n_bursts[k]
    lo, hi = cfg.deadline_slack[k]
    shelves = shelf_cells(layout)
    times = sorted({0} | {int(x) for x in rng.integers(5, int(cfg.horizon * 0.6), n_bursts - 1)})
    sizes = [n // len(times)] * len(times)
    for i in range(n - sum(sizes)):
        sizes[i] += 1
    bursts, oid = [], 0
    for t, size in zip(times, sizes):
        orders = []
        for _ in range(size):
            cell = shelves[int(rng.integers(len(shelves)))]
            orders.append(Order(order_id=oid, item_cell=cell,
                                weight=round(float(rng.uniform(0.5, 8.0)), 1),
                                fragile=bool(rng.random() < 0.25),
                                deadline=t + int(rng.integers(lo, hi + 1))))
            oid += 1
        bursts.append(Burst(t, orders))
    return bursts


@dataclass
class World:
    cfg: WorldConfig
    seed: int
    layout: WarehouseLayout = field(init=False)
    t: int = 0
    robot: Cell = (0, 0)
    battery: float = 0.0
    congested: Set[Cell] = field(default_factory=set)
    pending: Dict[int, Order] = field(default_factory=dict)   # arrived, not yet delivered
    carrying: List[Order] = field(default_factory=list)
    bursts: List[Burst] = field(default_factory=list)

    def __post_init__(self):
        self.layout = build_warehouse(self.cfg.difficulty)
        self.rng = make_rng(self.seed)
        self.robot = self.layout.charging_cell
        self.battery = self.cfg.battery_capacity
        self.bursts = generate_orders(self.cfg, self.layout, make_rng(self.seed + 1))
        self._aisles = [c for c in free_cells(self.layout) if c[1] >= 3]
        self.arrive_orders()

    # --- snapshots -----------------------------------------------------------
    def snapshot(self) -> WorldState:
        # every undelivered order, including the ones on board
        queue = tuple(sorted(list(self.pending.values()) + list(self.carrying),
                             key=lambda o: o.deadline))
        return WorldState(t=self.t, robot_cell=self.robot, battery_kwh=self.battery,
                          battery_capacity=self.cfg.battery_capacity, queue=queue,
                          congested_cells=tuple(sorted(self.congested)))

    @property
    def total_orders(self) -> int:
        return sum(len(b.orders) for b in self.bursts)

    # --- dynamics ------------------------------------------------------------
    def arrive_orders(self) -> List[Order]:
        new = [o for b in self.bursts if b.t == self.t for o in b.orders]
        for o in new:
            self.pending[o.order_id] = o
        return new

    def move(self, cell: Cell) -> None:
        """Move one cell (or stay). Moving into a congested cell is not allowed,
        and a drone with an empty battery cannot fly."""
        if self.battery <= 1e-9:
            return
        if cell != self.robot and cell in self.layout.neighbors(self.robot, self.congested):
            self.robot = cell
            self.battery = max(0.0, self.battery - self.cfg.move_drain)
        else:
            self.battery = max(0.0, self.battery - self.cfg.idle_drain)

    def charge(self) -> None:
        if self.robot == self.layout.charging_cell:
            self.battery = min(self.cfg.battery_capacity, self.battery + self.cfg.charge_rate)

    def tow_to_dock(self) -> None:
        self.robot = self.layout.charging_cell

    def update_congestion(self) -> None:
        self.congested = {c for c in self.congested if self.rng.random() >= self.cfg.p_clear}
        if len(self.congested) < self.cfg.max_congested and \
                self.rng.random() < self.cfg.p_congest[self.cfg.level]:
            cand = self._aisles[int(self.rng.integers(len(self._aisles)))]
            if cand != self.robot:
                self.congested.add(cand)

    def advance(self) -> List[Order]:
        self.t += 1
        self.update_congestion()
        return self.arrive_orders()
