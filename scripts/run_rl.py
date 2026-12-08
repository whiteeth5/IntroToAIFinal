"""Component 4 (Q-learning): train both exploration strategies over 10 seeds,
plot learning curves, compare with the MDP optimum.

    python -m scripts.run_rl
    python -m scripts.run_rl --seeds 5 --episodes 1000     # quicker

Defaults (seeds, episodes, learning rate, exploration) come from config.toml [rl].

Writes everything to results/rl/.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from mdp.env import WarehouseEnv
from mdp.solvers import policy_iteration
from mdp.warehouse import WarehouseParams, build_mdp
from rl.compare import compare_policies, start_value_fn
from rl.qlearning import EpsilonDecay, Optimistic, train
from shared.config import get
from shared.logging_hooks import EventLogger
from shared.schemas import Action, Battery

STRATEGIES = [EpsilonDecay(), Optimistic()]
COLORS = {"epsilon-decay": "#1f77b4", "optimistic": "#d62728"}


def battery_died(s, a, s2, r) -> bool:
    return s.battery != Battery.EMPTY and s2.battery == Battery.EMPTY


def recharge_at_medium(mdp, policy, visited=None) -> int:
    rech = mdp.a_index[Action.RECHARGE]
    return sum(1 for i, s in enumerate(mdp.states)
               if s.battery == Battery.MEDIUM and policy[i] == rech
               and (visited is None or visited[i]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=get("rl.seeds"))
    ap.add_argument("--episodes", type=int, default=get("rl.episodes"))
    ap.add_argument("--steps", type=int, default=get("rl.steps"))
    ap.add_argument("--out", default="results/rl")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    params = WarehouseParams()
    mdp = build_mdp(params)
    opt = policy_iteration(mdp)
    start = WarehouseEnv(params).reset()          # fixed start: HIGH, DOCK, no orders, LOW congestion
    si = mdp.s_index[start]
    eval_fn = start_value_fn(mdp, si)
    logger = EventLogger(out / "rl_events.jsonl")

    runs = {}
    rows = []
    for strat in STRATEGIES:
        runs[strat.name] = []
        for seed in range(args.seeds):
            env = WarehouseEnv(params, seed=seed)           # env RNG
            r = train(env, mdp.states, mdp.actions, start, args.episodes, args.steps, strat,
                      params.gamma, seed=get("rl.agent_seed_offset") + seed, event_fn=battery_died,
                      eval_fn=eval_fn, logger=logger)
            runs[strat.name].append(r)
            pol = r.greedy_policy()
            c = compare_policies(mdp, pol, opt.policy, opt.V, si, r.visits)
            visited = r.visits.sum(axis=1) >= get("rl.min_visits")
            rows.append({"strategy": strat.name, "seed": seed, **c,
                         "recharge_at_medium_visited": recharge_at_medium(mdp, pol, visited),
                         "recharge_at_medium_optimal_visited": recharge_at_medium(mdp, opt.policy, visited),
                         "battery_deaths_total": int(sum(r.episode_events)),
                         "battery_deaths_first_500": int(sum(r.episode_events[:500]))})

    with (out / "per_seed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {"config": {"seeds": args.seeds, "episodes": args.episodes, "steps": args.steps,
                          "gamma": params.gamma, "start_state": start.short(),
                          "alpha": f"1/N(s,a)^{get('rl.alpha_power')}",
                          "strategies": [vars(s) for s in STRATEGIES]},
               "optimal": {"V_start": float(opt.V[si]),
                           "recharge_at_medium_all": recharge_at_medium(mdp, opt.policy)}}
    print(f"Optimal V(start={start.short()}) = {opt.V[si]:.3f}   "
          f"({args.seeds} seeds x {args.episodes} episodes x {args.steps} steps)\n")
    keys = ["agree_strict_all", "agree_strict_visited", "agree_near_visited", "n_visited_states",
            "value_gap_start", "value_gap_mean", "recharge_at_medium_visited",
            "recharge_at_medium_optimal_visited", "battery_deaths_total", "battery_deaths_first_500"]
    for strat in STRATEGIES:
        rs = [r for r in rows if r["strategy"] == strat.name]
        summary[strat.name] = {k: {"mean": float(np.mean([r[k] for r in rs])),
                                   "min": float(np.min([r[k] for r in rs])),
                                   "max": float(np.max([r[k] for r in rs]))} for k in keys}
        print(f"{strat.name}:")
        for k in keys:
            d = summary[strat.name][k]
            print(f"  {k:36s} mean {d['mean']:8.3f}   [{d['min']:.3f}, {d['max']:.3f}]")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # learned policies (majority vote across seeds) next to the optimal one
    with (out / "learned_vs_optimal_policy.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["state", "optimal"] + [f"{s.name}_majority" for s in STRATEGIES]
                   + [f"{s.name}_agree_frac" for s in STRATEGIES])
        for i, s in enumerate(mdp.states):
            row, frac = [s.short(), mdp.actions[opt.policy[i]].value], []
            for strat in STRATEGIES:
                acts = [r.greedy_policy()[i] for r in runs[strat.name]]
                row.append(mdp.actions[np.bincount(acts, minlength=mdp.n_actions).argmax()].value)
                frac.append(f"{np.mean([a == opt.policy[i] for a in acts]):.2f}")
            w.writerow(row + frac)

    curves = {name: {"eval_episodes": rs[0].eval_episodes,
                     "eval_values": [r.eval_values for r in rs],
                     "episode_returns": [r.episode_returns for r in rs],
                     "battery_deaths": [r.episode_events for r in rs]} for name, rs in runs.items()}
    (out / "curves.json").write_text(json.dumps(curves))
    plot(curves, float(opt.V[si]), out)
    print(f"\nSaved to {out}/")


def _band(ax, x, ys, color, label):
    ys = np.asarray(ys)
    ax.plot(x, ys.mean(axis=0), color=color, label=f"{label} (mean)")
    ax.fill_between(x, ys.min(axis=0), ys.max(axis=0), color=color, alpha=0.2,
                    label=f"{label} (min-max)")


def _smooth(y, k=50):
    y = np.asarray(y, dtype=float)
    c = np.cumsum(np.insert(y, 0, 0.0))
    return (c[k:] - c[:-k]) / k


def plot(curves, v_opt, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(next(iter(curves.values()))["eval_values"])
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    for name, c in curves.items():
        col = COLORS.get(name)
        _band(axes[0], c["eval_episodes"], c["eval_values"], col, name)
        sm = [_smooth(r) for r in c["episode_returns"]]
        _band(axes[1], np.arange(len(sm[0])) + 50, sm, col, name)
        per100 = [np.add.reduceat(np.asarray(d), np.arange(0, len(d), 100)) for d in c["battery_deaths"]]
        _band(axes[2], np.arange(len(per100[0])) * 100 + 100, per100, col, name)
    axes[0].axhline(v_opt, ls="--", c="k", label=f"MDP optimum ({v_opt:.2f})")
    axes[0].set_ylim(v_opt - 8, v_opt + 2)  # first evals are far below; zoom on convergence
    axes[0].set(title="Value of greedy policy from the start state", xlabel="episode",
                ylabel="V^pi(start)  (evaluated offline)")
    axes[1].set(title="Training reward per episode (50-episode moving avg)", xlabel="episode",
                ylabel="undiscounted reward / episode")
    axes[2].set(title="Battery-died events per 100 episodes", xlabel="episode", ylabel="events")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(f"Q-learning, {n} seeds per strategy", y=1.02)
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
