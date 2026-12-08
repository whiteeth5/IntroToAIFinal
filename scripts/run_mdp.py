"""Component 3 (MDP planning): solve, compare VI vs PI, export, sensitivity.

    python -m scripts.run_mdp            # from the project root
    python -m scripts.run_mdp --gamma 0.9 --theta 1e-8

Defaults (gamma, rewards, noise, theta, sensitivity sweeps) come from config.toml.

Writes everything to results/mdp/.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from mdp.export import export
from mdp.sensitivity import plot, sweep
from mdp.solvers import policy_iteration, value_iteration
from mdp.warehouse import WarehouseParams, build_mdp
from shared.config import get
from shared.logging_hooks import EventLogger
from shared.schemas import Battery, Congestion, QueueLevel, State, Zone

HAND_PICKED = [
    State(Battery.HIGH, Zone.PICK, QueueLevel.SHORT, Congestion.LOW),
    State(Battery.MEDIUM, Zone.PICK, QueueLevel.SHORT, Congestion.LOW),
    State(Battery.MEDIUM, Zone.DOCK, QueueLevel.SHORT, Congestion.LOW),
    State(Battery.LOW, Zone.PICK, QueueLevel.LONG, Congestion.LOW),
    State(Battery.HIGH, Zone.PICK, QueueLevel.LONG, Congestion.HIGH),
    State(Battery.HIGH, Zone.DOCK, QueueLevel.EMPTY, Congestion.LOW),
    State(Battery.EMPTY, Zone.DOCK, QueueLevel.SHORT, Congestion.LOW),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamma", type=float, default=WarehouseParams().gamma)
    ap.add_argument("--theta", type=float, default=get("mdp.solver.theta"))
    ap.add_argument("--out", default="results/mdp")
    ap.add_argument("--no-sensitivity", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    params = WarehouseParams(gamma=args.gamma)
    mdp = build_mdp(params)
    mdp.validate()
    logger = EventLogger(out / "mdp_events.jsonl")

    vi = value_iteration(mdp, theta=args.theta, logger=logger)
    pi = policy_iteration(mdp, logger=logger)
    agree = bool((vi.policy == pi.policy).all())
    gap = float(np.max(np.abs(vi.V - pi.V)))

    print(f"Warehouse MDP: {mdp.n_states} states, {mdp.n_actions} actions, gamma={mdp.gamma}")
    print(f"Value Iteration : {vi.iterations} sweeps (stop when max|dV| < {args.theta:g})")
    print(f"Policy Iteration: {pi.iterations} improvement steps (exact linear-solve evaluation)")
    print(f"Policies agree  : {agree}   max |V_VI - V_PI| = {gap:.2e}")
    print("\nHand-picked states:")
    for s in HAND_PICKED:
        i = mdp.s_index[s]
        print(f"  {s.short():14s} -> {mdp.actions[pi.policy[i]].value:10s} V={pi.V[i]:7.2f}")

    # --- save everything later deliverables need --------------------------
    summary = {"n_states": mdp.n_states, "n_actions": mdp.n_actions, "gamma": mdp.gamma,
               "theta": args.theta, "vi_sweeps": vi.iterations, "pi_steps": pi.iterations,
               "policies_agree": agree, "max_value_gap": gap, "params": asdict(params)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "vi_history.json").write_text(json.dumps({
        "states": [s.short() for s in mdp.states], "theta": args.theta,
        "deltas": vi.deltas, "V": [v.tolist() for v in vi.history]}))
    (out / "pi_history.json").write_text(json.dumps({
        "states": [s.short() for s in mdp.states],
        "policies": [[mdp.actions[a].value for a in p] for p in pi.policy_history],
        "V": [v.tolist() for v in pi.value_history]}))
    with (out / "optimal_policy.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["state", "battery", "zone", "queue", "congestion", "action", "V_PI", "V_VI"])
        for i, s in enumerate(mdp.states):
            w.writerow([s.short(), s.battery.name, s.zone.name, s.queue.name, s.congestion.name,
                        mdp.actions[pi.policy[i]].value, f"{pi.V[i]:.6f}", f"{vi.V[i]:.6f}"])
    export(mdp, out / "mdp_explorer", policy=pi.policy, V=pi.V)
    _plot_convergence(vi, out / "vi_convergence.png")

    if not args.no_sensitivity:
        # parameters and values to sweep: config.toml [mdp.sensitivity]
        sweeps = {name: sweep(name, list(values), theta=args.theta)
                  for name, values in get("mdp.sensitivity").items()}
        rows = [r for rs in sweeps.values() for r in rs]
        with (out / "sensitivity.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        plot(sweeps, out / "sensitivity.png")
        print("\nSensitivity (states changed vs baseline / recharge at MEDIUM / at LOW):")
        for r in rows:
            print(f"  {r['param']:17s}={r['value']:<5g} VI sweeps={r['vi_sweeps']:4d} "
                  f"PI steps={r['pi_steps']:2d} changed={r['changed_vs_baseline']:2d} "
                  f"rech@MED={r['recharge_at_medium']:2d} rech@LOW={r['recharge_at_low']:2d} "
                  f"agree={r['vi_pi_agree']}")
    print(f"\nSaved to {out}/")


def _plot_convergence(vi, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(range(1, len(vi.deltas) + 1), vi.deltas)
    ax.axhline(vi.theta, ls="--", c="gray", label=f"theta = {vi.theta:g}")
    ax.set_xlabel("sweep")
    ax.set_ylabel("max |V_k+1 - V_k|")
    ax.set_title(f"Value Iteration convergence ({vi.iterations} sweeps)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
