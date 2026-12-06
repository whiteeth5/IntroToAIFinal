"""Export the MDP for MDP Explorer and compare Explorer's answer with ours.

The exact import format of the course's MDP Explorer was not available when
this was written, so two common shapes are produced:

  * <name>.json : {"gamma", "states", "actions",
                   "transitions": {state: {action: [{"next_state", "probability", "reward"}]}},
                   "solver": {"policy": {state: action}, "values": {state: V}}}
    (per state-action list of next-state / probability / reward, the layout most
     MDP web tools use)
  * <name>_transitions.csv : state,action,next_state,probability,reward (one row per edge)

If MDP Explorer wants something else, adapt `to_dict` only; every value comes
from the same TabularMDP the solvers use.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .core import TabularMDP


def _name(x) -> str:
    if hasattr(x, "short"):
        return x.short()
    if hasattr(x, "value"):
        return str(x.value)
    return str(x)


def to_dict(mdp: TabularMDP, policy: Optional[np.ndarray] = None,
            V: Optional[np.ndarray] = None, decimals: int = 10) -> dict:
    states = [_name(s) for s in mdp.states]
    actions = [_name(a) for a in mdp.actions]
    trans: Dict[str, Dict[str, list]] = {}
    for si, s in enumerate(states):
        trans[s] = {}
        for ai, a in enumerate(actions):
            row = mdp.P[ai, si]
            trans[s][a] = [{"next_state": states[j],
                            "probability": round(float(row[j]), decimals),
                            "reward": round(float(mdp.Rm[ai, si, j]), decimals)}
                           for j in np.nonzero(row)[0]]
    d = {"gamma": mdp.gamma, "states": states, "actions": actions, "transitions": trans}
    if policy is not None:
        d["solver"] = {"policy": {states[i]: actions[policy[i]] for i in range(len(states))}}
        if V is not None:
            d["solver"]["values"] = {states[i]: float(V[i]) for i in range(len(states))}
    return d


def export(mdp: TabularMDP, out_dir: str | Path, name: str = "warehouse_mdp",
           policy=None, V=None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = to_dict(mdp, policy, V)
    json_path = out / f"{name}.json"
    json_path.write_text(json.dumps(d, indent=1))
    with (out / f"{name}_transitions.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["state", "action", "next_state", "probability", "reward"])
        for s, acts in d["transitions"].items():
            for a, edges in acts.items():
                for e in edges:
                    w.writerow([s, a, e["next_state"], e["probability"], e["reward"]])
    if policy is not None:
        with (out / f"{name}_solution.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["state", "action", "value"])
            for s in d["states"]:
                w.writerow([s, d["solver"]["policy"][s], d["solver"].get("values", {}).get(s, "")])
    return json_path


def compare_with_explorer(mdp: TabularMDP, policy: np.ndarray, V: np.ndarray,
                          explorer_csv: str | Path, value_tol: float = 1e-3) -> dict:
    """Read Explorer's solution (CSV with columns state,action[,value]) and report
    disagreements. Use this for the 'MDP Explorer check' evidence."""
    names = [_name(s) for s in mdp.states]
    acts = [_name(a) for a in mdp.actions]
    ours = {names[i]: (acts[policy[i]], float(V[i])) for i in range(len(names))}
    policy_diff, value_diff = [], []
    with Path(explorer_csv).open() as f:
        for row in csv.DictReader(f):
            s = row["state"]
            if s not in ours:
                continue
            if row.get("action") and row["action"] != ours[s][0]:
                policy_diff.append((s, ours[s][0], row["action"]))
            if row.get("value"):
                if abs(float(row["value"]) - ours[s][1]) > value_tol:
                    value_diff.append((s, ours[s][1], float(row["value"])))
    return {"policy_disagreements": policy_diff, "value_disagreements": value_diff}
