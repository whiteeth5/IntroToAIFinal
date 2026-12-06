"""Sensitivity of the optimal policy to gamma and to one reward / transition parameter.

Option 4 study point: does the optimal policy recharge early (at MEDIUM battery)?
We count 'early recharge' states = states with battery MEDIUM where the policy
is RECHARGE, and states whose action differs from the baseline policy.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from shared.schemas import Action, Battery

from .solvers import policy_iteration, value_iteration
from .warehouse import WarehouseParams, build_mdp, with_params


def _summary(mdp, policy, baseline=None) -> Dict:
    rech = mdp.a_index[Action.RECHARGE]
    early = sum(1 for i, s in enumerate(mdp.states)
                if s.battery == Battery.MEDIUM and policy[i] == rech)
    low = sum(1 for i, s in enumerate(mdp.states)
              if s.battery == Battery.LOW and policy[i] == rech)
    counts = {a.value: int((policy == i).sum()) for i, a in enumerate(mdp.actions)}
    d = {"recharge_at_medium": early, "recharge_at_low": low, **{f"n_{k}": v for k, v in counts.items()}}
    if baseline is not None:
        d["changed_vs_baseline"] = int((policy != baseline).sum())
    return d


def sweep(param: str, values: Sequence[float], base: WarehouseParams = WarehouseParams(),
          theta: float = 1e-6) -> List[Dict]:
    base_pol = policy_iteration(build_mdp(base)).policy
    rows = []
    for v in values:
        p = with_params(base, **{param: v})
        mdp = build_mdp(p)
        vi = value_iteration(mdp, theta=theta, keep_history=False)
        pi = policy_iteration(mdp)
        rows.append({"param": param, "value": v, "vi_sweeps": vi.iterations,
                     "pi_steps": pi.iterations,
                     "vi_pi_agree": bool((vi.policy == pi.policy).all()),
                     "mean_V": float(pi.V.mean()),
                     **_summary(mdp, pi.policy, base_pol)})
    return rows


def plot(rows_by_param: Dict[str, List[Dict]], path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(rows_by_param), figsize=(5.5 * len(rows_by_param), 4))
    axes = np.atleast_1d(axes)
    for ax, (param, rows) in zip(axes, rows_by_param.items()):
        x = [r["value"] for r in rows]
        ax.plot(x, [r["changed_vs_baseline"] for r in rows], "o-", label="states changed vs baseline")
        ax.plot(x, [r["recharge_at_medium"] for r in rows], "s-", label="RECHARGE at MEDIUM battery")
        ax.plot(x, [r["recharge_at_low"] for r in rows], "^-", label="RECHARGE at LOW battery")
        ax.set_xlabel(param)
        ax.set_ylabel("number of states (of 72)")
        ax.set_title(f"Policy sensitivity to {param}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
