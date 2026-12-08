from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from csp.tote_csp import TotePackingCSP, ToteSlot
from game.warehouse_games import WarehouseGameSolver
from search.grid_search import astar_search, build_warehouse, ucs_search
from shared.config import get
from shared.logging_hooks import EventLogger
from shared.schemas import Cell, DIFFICULTY_SEEDS, Order, WorldState, make_rng


def build_sample_orders(layout, rng, count: int = 5) -> List[Order]:
    forbidden = set(layout.blocked_cells) | {layout.packing_cell, layout.charging_cell}
    free_cells: List[Cell] = [
        (r, c)
        for r in range(layout.rows)
        for c in range(layout.cols)
        if (r, c) not in forbidden
    ]
    chosen_indices = rng.choice(len(free_cells), size=min(count, len(free_cells)), replace=False)
    orders: List[Order] = []
    for idx, raw_i in enumerate(chosen_indices, start=1):
        cell = free_cells[int(raw_i)]
        weight = round(float(rng.choice([1.5, 2.0, 3.5, 5.5, 6.5])), 1)
        fragile = bool(weight < 4.0 and (idx % 2 == 1))
        deadline = int(rng.integers(85, 130))
        orders.append(
            Order(
                order_id=idx,
                item_cell=cell,
                weight=weight,
                fragile=fragile,
                deadline=deadline,
            )
        )
    return orders


def run_unified_simulation(
    difficulty: str = "easy",
    sim_steps: int = 8,
    mode: str = "expectimax",
    out_dir: str = "results/sim",
) -> dict:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    logger = EventLogger(out_path / f"sim_{difficulty}_{mode}.jsonl")

    seed = DIFFICULTY_SEEDS[difficulty]
    rng = make_rng(seed + 2026)
    layout = build_warehouse(difficulty=difficulty)

    # 1. CSP Tote Packing & Picker Assignment
    orders = build_sample_orders(layout, rng, count=5)
    slots = [
        ToteSlot("P1:T0", "P1", max_weight=10.0, max_items=3),
        ToteSlot("P1:T1", "P1", max_weight=10.0, max_items=3),
        ToteSlot("P2:T0", "P2", max_weight=10.0, max_items=3),
        ToteSlot("P2:T1", "P2", max_weight=10.0, max_items=3),
    ]
    csp = TotePackingCSP(layout, orders, slots, current_step=0, logger=logger)
    assignment = csp.solve()

    # 2. Initial Baseline Route (UCS vs A*) to first order cell
    goal_cell = orders[0].item_cell
    start_cell: Cell = (layout.rows - 1, 2)
    ucs_path, ucs_metrics = ucs_search(layout, start_cell, goal_cell, logger=logger, step=0)
    astar_path, astar_metrics = astar_search(layout, start_cell, goal_cell, logger=logger, step=0)

    # 3. Game-Tree Step-by-Step Simulation Loop
    solver = WarehouseGameSolver(layout, seed=seed, logger=logger)
    congested: List[Cell] = []
    world = WorldState(
        t=0,
        robot_cell=start_cell,
        battery_kwh=9.0,
        battery_capacity=10.0,
        congested_cells=tuple(congested),
    )

    trajectory: List[dict] = []
    total_nodes = 0
    total_pruned = 0
    total_chance = 0

    for t in range(sim_steps):
        current_goal = orders[t % len(orders)].item_cell
        world = WorldState(
            t=t,
            robot_cell=world.robot_cell,
            battery_kwh=world.battery_kwh,
            battery_capacity=world.battery_capacity,
            congested_cells=tuple(congested),
        )

        if mode == "minimax":
            move, score, info = solver.minimax_alpha_beta(world, current_goal, depth=2)
        else:
            move, score, info = solver.expectimax(world, current_goal, depth=2)

        total_nodes += info.get("nodes_evaluated", 0)
        total_pruned += info.get("pruned_branches", 0)
        total_chance += info.get("chance_branches", 0)

        next_cell = move if move is not None else world.robot_cell
        moved = next_cell != world.robot_cell
        next_battery = max(0.0, world.battery_kwh - (0.05 if moved else 0.01))

        # Occasional deterministic congestion shift via seeded rng for reproducibility
        if t % 3 == 2:
            nbs = [
                nb
                for nb in layout.neighbors(current_goal)
                if nb not in {next_cell, current_goal, layout.packing_cell, layout.charging_cell}
            ]
            if nbs:
                pick_idx = int(rng.integers(0, len(nbs)))
                congested = [nbs[pick_idx]]
            else:
                congested = []
        else:
            congested = []

        trajectory.append(
            {
                "t": t,
                "from": world.robot_cell,
                "to": next_cell,
                "goal": current_goal,
                "score": round(float(score), 3),
                "battery_kwh": round(next_battery, 3),
                "congested_next": list(congested),
            }
        )

        world = WorldState(
            t=t + 1,
            robot_cell=next_cell,
            battery_kwh=next_battery,
            battery_capacity=world.battery_capacity,
            congested_cells=tuple(congested),
        )

    summary = {
        "difficulty": difficulty,
        "mode": mode,
        "steps": sim_steps,
        "csp_solved": assignment is not None,
        "csp_assignment": assignment,
        "csp_stats": csp.stats,
        "initial_route_check": {
            "goal": goal_cell,
            "ucs_cost": ucs_metrics["cost"],
            "astar_cost": astar_metrics["cost"],
            "ucs_steps": len(ucs_path) - 1 if ucs_path else None,
            "astar_steps": len(astar_path) - 1 if astar_path else None,
        },
        "game_totals": {
            "nodes_evaluated": total_nodes,
            "pruned_branches": total_pruned,
            "chance_branches": total_chance,
            "final_cell": world.robot_cell,
            "final_battery_kwh": round(world.battery_kwh, 3),
        },
        "trajectory": trajectory,
    }

    (out_path / f"summary_{difficulty}_{mode}.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    diff, steps = get("warehouse_sim.difficulty"), get("warehouse_sim.steps")
    exp_res = run_unified_simulation(diff, sim_steps=steps, mode="expectimax")
    mm_res = run_unified_simulation(diff, sim_steps=steps, mode="minimax")
    print("Expectimax summary:", json.dumps({k: v for k, v in exp_res.items() if k != "trajectory"}, indent=2))
    print("Minimax summary:", json.dumps({k: v for k, v in mm_res.items() if k != "trajectory"}, indent=2))