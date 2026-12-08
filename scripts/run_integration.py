"""Days 5-6: end-to-end runs of the integrated agent on the easy / medium / hard seeds.

    python -m scripts.run_integration

1. Main runs: each difficulty seed (11, 22, 33) with the MDP policy and with the
   Q-learning policy, VPI-gated inspection, expectimax game tree. Full event logs.
2. Game-tree variant: the same runs with alpha-beta instead of expectimax.
3. Inspection experiment: VPI gate vs never inspect vs always inspect, over 10
   seeds per difficulty (packages per run are few, so one seed is too noisy).

Writes everything to results/integration/.
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from shared.config import get
from shared.logging_hooks import EventLogger
from shared.schemas import DIFFICULTY_SEEDS
from sim.episode import RunConfig, run_episode
from sim.partner_b import HighLevelPolicy

DIFFS = ("easy", "medium", "hard")
SUMMARY_KEYS = ["net_utility", "delivered_on_time", "delivered_late", "undelivered",
                "packages_shipped", "packages_discarded", "packages_inspected", "damaged_shipped",
                "good_discarded", "package_utility", "downtime_paid", "battery_deaths",
                "recharge_turns", "policy_decisions", "safety_overrides", "astar_calls", "astar_nodes_expanded",
                "game_calls", "game_nodes", "game_pruned", "csp_calls", "csp_solved",
                "csp_backtracks", "csp_excluded_orders", "runtime_s"]


def main(out="results/integration", extra_seeds=None):
    extra_seeds = get("integration.extra_seeds") if extra_seeds is None else extra_seeds
    out = Path(out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    policies = {"mdp": HighLevelPolicy("mdp"), "q": HighLevelPolicy("q", seed=0)}
    agree = np.mean([policies["mdp"].table[s] == policies["q"].table[s] for s in policies["mdp"].table])
    print(f"Q-learning policy agrees with the MDP policy on {agree:.0%} of the {len(policies['mdp'].table)} states\n")

    rows, curves = [], {}
    print("Main runs (VPI inspection):")
    for game in ("expectimax", "alphabeta"):
        for pol in ("mdp", "q"):
            for d in DIFFS:
                cfg = RunConfig(difficulty=d, policy=pol, game=game)
                name = f"{d}_{pol}_{game}"
                log = EventLogger(out / "logs" / f"{name}.jsonl") if game == "expectimax" else EventLogger()
                r = run_episode(cfg, logger=log, policy=policies[pol])
                rows.append({"run": name, "difficulty": d, "seed": DIFFICULTY_SEEDS[d], "policy": pol,
                             "game": game, "inspection": "vpi",
                             **{k: getattr(r, k) for k in SUMMARY_KEYS}, "actions": json.dumps(r.actions)})
                if game == "expectimax":
                    curves[name] = r.utility_by_turn
                print(f"  {name:28s} net utility {r.net_utility:7.1f}  on time {r.delivered_on_time:2d}"
                      f"  late {r.delivered_late:2d}  undelivered {r.undelivered:2d}"
                      f"  battery deaths {r.battery_deaths}  inspected {r.packages_inspected}"
                      f"  game calls {r.game_calls} (pruned {r.game_pruned})"
                      f"  overrides {r.safety_overrides}")
    with (out / "runs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out / "curves.json").write_text(json.dumps(curves))

    print(f"\nInspection experiment ({extra_seeds} seeds per difficulty, MDP policy):")
    exp_rows = []
    for d in DIFFS:
        for mode in ("vpi", "never", "always"):
            vals = []
            for k in range(extra_seeds):
                seed = DIFFICULTY_SEEDS[d] * 100 + k
                r = run_episode(RunConfig(difficulty=d, inspection=mode, seed=seed), policy=policies["mdp"])
                vals.append(r)
                exp_rows.append({"difficulty": d, "inspection": mode, "seed": seed,
                                 **{k2: getattr(r, k2) for k2 in SUMMARY_KEYS}})
            pk = sum(v.packages_shipped + v.packages_discarded for v in vals)
            print(f"  {d:6s} {mode:6s} package utility / package {sum(v.package_utility for v in vals) / pk:6.2f}"
                  f"   inspected {sum(v.packages_inspected for v in vals):3d}/{pk}"
                  f"   damaged shipped {sum(v.damaged_shipped for v in vals):2d}"
                  f"   good discarded {sum(v.good_discarded for v in vals):2d}")
    with (out / "inspection_experiment.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(exp_rows[0].keys()))
        w.writeheader()
        w.writerows(exp_rows)

    summary = {"policy_agreement_q_vs_mdp": float(agree), "main_runs": rows,
               "inspection": _inspection_summary(exp_rows)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    plot(curves, summary["inspection"], out, extra_seeds)
    print(f"\nSaved to {out}/")


def _inspection_summary(exp_rows):
    out = {}
    for d in DIFFS:
        for mode in ("vpi", "never", "always"):
            rs = [r for r in exp_rows if r["difficulty"] == d and r["inspection"] == mode]
            pk = sum(r["packages_shipped"] + r["packages_discarded"] for r in rs)
            out[f"{d}/{mode}"] = {
                "packages": pk,
                "utility_per_package": sum(r["package_utility"] for r in rs) / max(pk, 1),
                "inspected": sum(r["packages_inspected"] for r in rs),
                "damaged_shipped": sum(r["damaged_shipped"] for r in rs),
                "good_discarded": sum(r["good_discarded"] for r in rs),
                "mean_net_utility": float(np.mean([r["net_utility"] for r in rs])),
            }
    return out


def plot(curves, insp, out, extra_seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    colors = {"easy": "#2ca02c", "medium": "#ff7f0e", "hard": "#d62728"}
    for name, ys in curves.items():
        d, pol, _ = name.split("_")
        axes[0].plot(ys, color=colors[d], ls="-" if pol == "mdp" else "--",
                     label=f"{d}, {'MDP' if pol == 'mdp' else 'Q-learning'} policy")
    axes[0].set(title="Cumulative net utility per turn (difficulty seeds "
                      + " / ".join(str(DIFFICULTY_SEEDS[d]) for d in DIFFS) + ")",
                xlabel="turn", ylabel="net utility")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    modes = ("vpi", "never", "always")
    x = np.arange(len(DIFFS))
    for i, mode in enumerate(modes):
        axes[1].bar(x + (i - 1) * 0.27, [insp[f"{d}/{mode}"]["utility_per_package"] for d in DIFFS],
                    0.27, label={"vpi": "VPI gate", "never": "never inspect",
                                 "always": "always inspect"}[mode])
    axes[1].set_xticks(x, DIFFS)
    axes[1].set(title=f"Package utility per package ($), {extra_seeds} seeds per difficulty",
                ylabel="$ per package")
    axes[1].grid(alpha=0.3, axis="y")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "integration.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
