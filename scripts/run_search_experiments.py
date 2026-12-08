from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Dict, List, Optional

from search.grid_search import (
    WarehouseLayout,
    astar_search,
    bfs_search,
    build_warehouse,
    h_manhattan,
    h_one_way_aware,
    ucs_search,
)
from shared.config import get
from shared.logging_hooks import EventLogger
from shared.schemas import Cell, DIFFICULTY_SEEDS, make_rng


def sample_free_cells(layout: WarehouseLayout, rng, count: int) -> List[Cell]:
    forbidden = set(layout.blocked_cells) | {layout.packing_cell, layout.charging_cell}
    free = [
        (r, c)
        for r in range(layout.rows)
        for c in range(layout.cols)
        if (r, c) not in forbidden
    ]
    indices = rng.choice(len(free), size=min(count, len(free)), replace=False)
    return [free[int(i)] for i in indices]


def check_path_consistency(layout: WarehouseLayout, path: List[Cell], goal: Cell, heuristic_fn) -> bool:
    """
    For a consistent heuristic h:
      h(n) <= cost(n, n') + h(n')  (here step cost is 1.0)
    Returns True if no violation occurs along `path`.
    """
    if len(path) <= 1:
        return True
    for i in range(len(path) - 1):
        curr, nxt = path[i], path[i + 1]
        h_curr = heuristic_fn(layout, curr, goal)
        h_nxt = heuristic_fn(layout, nxt, goal)
        if h_curr > 1.0 + h_nxt + 1e-9:
            return False
    return True


def run_experiments(trials_per_difficulty: Optional[int] = None, out_dir: str = "results/search") -> dict:
    if trials_per_difficulty is None:
        trials_per_difficulty = get("search.trials_per_difficulty")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    logger = EventLogger(out_path / "search_events.jsonl")

    summary: Dict[str, dict] = {}
    all_rows: List[dict] = []

    for diff in ("easy", "medium", "hard"):
        base_seed = DIFFICULTY_SEEDS[diff]
        rng = make_rng(base_seed + 1000)
        layout = build_warehouse(difficulty=diff)

        mismatches = 0
        consistency_violations_manhattan = 0
        consistency_violations_oneway = 0
        valid_trials = 0
        agg: Dict[str, List[float]] = defaultdict(list)

        trial_idx = 0
        while valid_trials < trials_per_difficulty and trial_idx < trials_per_difficulty * 5:
            trial_idx += 1
            start, goal = sample_free_cells(layout, rng, 2)

            bfs_path, bfs_m = bfs_search(layout, start, goal, logger=logger, step=valid_trials)
            ucs_path, ucs_m = ucs_search(layout, start, goal, logger=logger, step=valid_trials)
            astar_man_path, astar_man_m = astar_search(
                layout, start, goal, heuristic_fn=h_manhattan, heuristic_name="manhattan", logger=logger, step=valid_trials
            )
            astar_ow_path, astar_ow_m = astar_search(
                layout, start, goal, heuristic_fn=h_one_way_aware, heuristic_name="one_way_aware", logger=logger, step=valid_trials
            )

            if not ucs_path or not astar_man_path or not astar_ow_path:
                continue

            valid_trials += 1

            if abs(astar_man_m["cost"] - ucs_m["cost"]) > 1e-9 or abs(astar_ow_m["cost"] - ucs_m["cost"]) > 1e-9:
                mismatches += 1

            if not check_path_consistency(layout, astar_man_path, goal, h_manhattan):
                consistency_violations_manhattan += 1
            if not check_path_consistency(layout, astar_ow_path, goal, h_one_way_aware):
                consistency_violations_oneway += 1

            for label, m in [
                ("bfs", bfs_m),
                ("ucs", ucs_m),
                ("astar_manhattan", astar_man_m),
                ("astar_one_way", astar_ow_m),
            ]:
                agg[f"{label}_expanded"].append(m["nodes_expanded"])
                agg[f"{label}_generated"].append(m["nodes_generated"])
                agg[f"{label}_frontier"].append(m["max_frontier"])
                agg[f"{label}_runtime_ms"].append(m["runtime_ms"])

            all_rows.append({
                "difficulty": diff,
                "trial": valid_trials,
                "start": start,
                "goal": goal,
                "ucs_cost": ucs_m["cost"],
                "astar_man_cost": astar_man_m["cost"],
                "astar_ow_cost": astar_ow_m["cost"],
                "bfs_expanded": bfs_m["nodes_expanded"],
                "ucs_expanded": ucs_m["nodes_expanded"],
                "astar_man_expanded": astar_man_m["nodes_expanded"],
                "astar_ow_expanded": astar_ow_m["nodes_expanded"],
            })

        def avg(key: str) -> float:
            vals = agg.get(key, [])
            return round(sum(vals) / len(vals), 2) if vals else 0.0

        diff_summary = {
            "valid_trials": valid_trials,
            "astar_ucs_cost_mismatches": mismatches,
            "manhattan_consistency_violations": consistency_violations_manhattan,
            "one_way_consistency_violations": consistency_violations_oneway,
            "avg_nodes_expanded": {
                "bfs": avg("bfs_expanded"),
                "ucs": avg("ucs_expanded"),
                "astar_manhattan": avg("astar_manhattan_expanded"),
                "astar_one_way": avg("astar_one_way_expanded"),
            },
            "avg_max_frontier": {
                "bfs": avg("bfs_frontier"),
                "ucs": avg("ucs_frontier"),
                "astar_manhattan": avg("astar_manhattan_frontier"),
                "astar_one_way": avg("astar_one_way_frontier"),
            },
            "avg_runtime_ms": {
                "bfs": avg("bfs_runtime_ms"),
                "ucs": avg("ucs_runtime_ms"),
                "astar_manhattan": avg("astar_manhattan_runtime_ms"),
                "astar_one_way": avg("astar_one_way_runtime_ms"),
            },
        }
        summary[diff] = diff_summary
        logger.log("search", "experiment_summary", valid_trials, {"difficulty": diff, **diff_summary})

    (out_path / "summary.json").write_text(json.dumps({"summary": summary, "trials": all_rows}, indent=2))
    return summary


if __name__ == "__main__":
    results = run_experiments()
    print(json.dumps(results, indent=2))