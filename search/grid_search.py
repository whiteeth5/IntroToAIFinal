from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
import time
from typing import Callable, Dict, List, Optional, Set, Tuple

from shared.config import get
from shared.logging_hooks import EventLogger, NULL_LOGGER
from shared.schemas import Cell, DIFFICULTY_SEEDS, Order, WorldState, make_rng


@dataclass
class WarehouseLayout:
    rows: int = 15
    cols: int = 15
    blocked_cells: Set[Cell] = field(default_factory=set)
    # Optional one-way restriction: from_cell -> allowed next_cell
    one_way_edges: Dict[Cell, Cell] = field(default_factory=dict)
    packing_cell: Cell = (14, 0)
    charging_cell: Cell = (14, 1)

    def in_bounds(self, cell: Cell) -> bool:
        r, c = cell
        return 0 <= r < self.rows and 0 <= c < self.cols

    def neighbors(self, cell: Cell, extra_blocked: Optional[Set[Cell]] = None) -> List[Cell]:
        blocked = set(self.blocked_cells)
        if extra_blocked:
            blocked |= extra_blocked

        if cell in self.one_way_edges:
            nxt = self.one_way_edges[cell]
            return [nxt] if self.in_bounds(nxt) and nxt not in blocked else []

        r, c = cell
        candidates: List[Cell] = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
        return [p for p in candidates if self.in_bounds(p) and p not in blocked]


def build_warehouse(difficulty: str = "easy", rows: Optional[int] = None,
                    cols: Optional[int] = None) -> WarehouseLayout:
    rows = get("grid.rows") if rows is None else rows
    cols = get("grid.cols") if cols is None else cols
    seed = DIFFICULTY_SEEDS.get(difficulty, 11)
    rng = make_rng(seed)

    blocked: Set[Cell] = set()
    one_way: Dict[Cell, Cell] = {}

    for r in range(2, rows - 2):
        for c in range(3, cols - 2, 3):
            if (r + c) % 4 != 0:
                blocked.add((r, c))

    # One-way northbound aisle on column 2
    for r in range(rows - 1, 0, -1):
        src, dst = (r, 2), (r - 1, 2)
        if src not in blocked and dst not in blocked:
            one_way[src] = dst

    packing: Cell = (rows - 1, 0)
    dock: Cell = (rows - 1, 1)
    blocked.discard(packing)
    blocked.discard(dock)

    extra = get("grid.extra_blocks")
    extra_blocks = extra.get(difficulty, extra["easy"])
    for _ in range(extra_blocks):
        cand: Cell = (int(rng.integers(1, rows - 1)), int(rng.integers(3, cols - 1)))
        if cand not in (packing, dock) and cand not in one_way:
            blocked.add(cand)

    return WarehouseLayout(
        rows=rows,
        cols=cols,
        blocked_cells=blocked,
        one_way_edges=one_way,
        packing_cell=packing,
        charging_cell=dock,
    )


def h_manhattan(layout: WarehouseLayout, a: Cell, b: Cell) -> float:
    return float(abs(a[0] - b[0]) + abs(a[1] - b[1]))


def h_one_way_aware(layout: WarehouseLayout, curr: Cell, goal: Cell) -> float:
    if curr == goal:
        return 0.0
    if curr in layout.one_way_edges:
        nxt = layout.one_way_edges[curr]
        if not layout.in_bounds(nxt) or nxt in layout.blocked_cells:
            return float("inf")
        return 1.0 + h_manhattan(layout, nxt, goal)
    return h_manhattan(layout, curr, goal)


def bfs_search(
    layout: WarehouseLayout,
    start: Cell,
    goal: Cell,
    congested: Optional[Set[Cell]] = None,
    logger: EventLogger = NULL_LOGGER,
    step: int = 0,
) -> Tuple[List[Cell], dict]:
    t0 = time.perf_counter()
    congested = congested or set()
    queue = deque([(start, [start])])
    visited = {start}
    metrics = {"algorithm": "bfs", "nodes_expanded": 0, "nodes_generated": 1, "max_frontier": 1, "cost": float("inf")}

    while queue:
        metrics["max_frontier"] = max(metrics["max_frontier"], len(queue))
        curr, path = queue.popleft()
        if curr == goal:
            metrics["cost"] = float(len(path) - 1)
            metrics["runtime_ms"] = (time.perf_counter() - t0) * 1000.0
            logger.log("search", "path_found", step, {"start": start, "goal": goal, **metrics})
            return path, metrics

        metrics["nodes_expanded"] += 1
        for nxt in layout.neighbors(curr, extra_blocked=congested):
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, path + [nxt]))
                metrics["nodes_generated"] += 1

    metrics["runtime_ms"] = (time.perf_counter() - t0) * 1000.0
    logger.log("search", "path_not_found", step, {"start": start, "goal": goal, **metrics})
    return [], metrics


def ucs_search(
    layout: WarehouseLayout,
    start: Cell,
    goal: Cell,
    congested: Optional[Set[Cell]] = None,
    logger: EventLogger = NULL_LOGGER,
    step: int = 0,
) -> Tuple[List[Cell], dict]:
    t0 = time.perf_counter()
    congested = congested or set()
    frontier: List[Tuple[float, int, Cell, List[Cell]]] = [(0.0, 0, start, [start])]
    best_g: Dict[Cell, float] = {start: 0.0}
    counter = 1
    metrics = {"algorithm": "ucs", "nodes_expanded": 0, "nodes_generated": 1, "max_frontier": 1, "cost": float("inf")}

    while frontier:
        metrics["max_frontier"] = max(metrics["max_frontier"], len(frontier))
        g_cost, _, curr, path = heapq.heappop(frontier)
        if g_cost > best_g.get(curr, float("inf")):
            continue
        if curr == goal:
            metrics["cost"] = g_cost
            metrics["runtime_ms"] = (time.perf_counter() - t0) * 1000.0
            logger.log("search", "path_found", step, {"start": start, "goal": goal, **metrics})
            return path, metrics

        metrics["nodes_expanded"] += 1
        for nxt in layout.neighbors(curr, extra_blocked=congested):
            new_g = g_cost + 1.0
            if new_g < best_g.get(nxt, float("inf")):
                best_g[nxt] = new_g
                heapq.heappush(frontier, (new_g, counter, nxt, path + [nxt]))
                counter += 1
                metrics["nodes_generated"] += 1

    metrics["runtime_ms"] = (time.perf_counter() - t0) * 1000.0
    logger.log("search", "path_not_found", step, {"start": start, "goal": goal, **metrics})
    return [], metrics


def astar_search(
    layout: WarehouseLayout,
    start: Cell,
    goal: Cell,
    heuristic_fn: Callable[[WarehouseLayout, Cell, Cell], float] = h_one_way_aware,
    heuristic_name: str = "one_way_aware",
    congested: Optional[Set[Cell]] = None,
    logger: EventLogger = NULL_LOGGER,
    step: int = 0,
) -> Tuple[List[Cell], dict]:
    t0 = time.perf_counter()
    congested = congested or set()
    h0 = heuristic_fn(layout, start, goal)
    frontier: List[Tuple[float, float, int, Cell, List[Cell]]] = [(h0, 0.0, 0, start, [start])]
    best_g: Dict[Cell, float] = {start: 0.0}
    counter = 1
    metrics = {
        "algorithm": "astar",
        "heuristic": heuristic_name,
        "nodes_expanded": 0,
        "nodes_generated": 1,
        "max_frontier": 1,
        "cost": float("inf"),
    }

    while frontier:
        metrics["max_frontier"] = max(metrics["max_frontier"], len(frontier))
        _, g_cost, _, curr, path = heapq.heappop(frontier)
        if g_cost > best_g.get(curr, float("inf")):
            continue
        if curr == goal:
            metrics["cost"] = g_cost
            metrics["runtime_ms"] = (time.perf_counter() - t0) * 1000.0
            logger.log("search", "path_found", step, {"start": start, "goal": goal, **metrics})
            return path, metrics

        metrics["nodes_expanded"] += 1
        for nxt in layout.neighbors(curr, extra_blocked=congested):
            new_g = g_cost + 1.0
            if new_g < best_g.get(nxt, float("inf")):
                best_g[nxt] = new_g
                h = heuristic_fn(layout, nxt, goal)
                heapq.heappush(frontier, (new_g + h, new_g, counter, nxt, path + [nxt]))
                counter += 1
                metrics["nodes_generated"] += 1

    metrics["runtime_ms"] = (time.perf_counter() - t0) * 1000.0
    logger.log("search", "path_not_found", step, {"start": start, "goal": goal, **metrics})
    return [], metrics


def plan_from_world_state(
    state: WorldState,
    goal: Cell,
    difficulty: str = "easy",
    logger: EventLogger = NULL_LOGGER,
) -> Tuple[List[Cell], dict]:
    layout = build_warehouse(difficulty=difficulty)
    return astar_search(
        layout=layout,
        start=state.robot_cell,
        goal=goal,
        congested=set(state.congested_cells),
        logger=logger,
        step=state.t,
    )