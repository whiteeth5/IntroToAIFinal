"""Decision network: ship / discard now, or pause the line for CameraInspection first.

Utility U(action, DamagedItem) in dollars, minus the downtime cost if inspecting.

    EU(act now | e)        = max_a  sum_d P(d | e) U(a, d)
    EU(inspect first | e)  = sum_c P(c | e) max_a sum_d P(d | e, c) U(a, d)
    VPI(Camera | e)        = EU(inspect first | e) - EU(act now | e)   (always >= 0)

Buy the inspection exactly when VPI > downtime cost.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from shared.config import config_defaults
from .network import C, CPTs, D, build_factors, query

ACTIONS = ("ship", "discard")


@dataclass(frozen=True)
@config_defaults("bayes.utilities")   # values: config.toml [bayes.utilities]
class Utilities:
    ship_ok: float = 20.0          # sale completed
    ship_damaged: float = -60.0    # refund + return shipping + goodwill
    discard_ok: float = -30.0      # threw away a good item
    discard_damaged: float = -5.0  # disposal cost
    downtime_cost: float = 5.0     # pausing the line for the camera

    def u(self, action: str, damaged: bool) -> float:
        if action == "ship":
            return self.ship_damaged if damaged else self.ship_ok
        return self.discard_damaged if damaged else self.discard_ok


def best_action(p_damaged: float, U: Utilities):
    eus = {a: (1 - p_damaged) * U.u(a, False) + p_damaged * U.u(a, True) for a in ACTIONS}
    a = max(eus, key=eus.get)
    return a, eus[a], eus


def analyse(evidence: Dict[str, bool], U: Utilities = Utilities(), cpts: CPTs = CPTs(),
            congestion_high: bool = False) -> Dict:
    fs = build_factors(cpts, congestion_high, with_camera=True)
    p_d = query(fs, D, evidence)
    act_now, eu_now, eus_now = best_action(p_d, U)
    p_flag = query(fs, C, evidence)
    branches = {}
    eu_info = 0.0
    for flag, p_c in ((True, p_flag), (False, 1 - p_flag)):
        p_d_c = query(fs, D, {**evidence, C: flag})
        a, eu, _ = best_action(p_d_c, U)
        branches["flag" if flag else "no_flag"] = {"p": p_c, "p_damaged": p_d_c, "action": a, "eu": eu}
        eu_info += p_c * eu
    vpi = eu_info - eu_now
    inspect = vpi > U.downtime_cost
    return {"p_damaged": p_d, "act_now": act_now, "eu_act_now": eu_now, "eus_now": eus_now,
            "eu_with_info": eu_info, "vpi": vpi, "downtime_cost": U.downtime_cost,
            "inspect": inspect, "branches": branches,
            "decision": "inspect first" if inspect else act_now}


def should_inspect(evidence: Dict[str, bool], downtime_cost: float,
                   congestion_high: bool = False) -> bool:
    """VPI sensing gate for the integrated main loop (Days 5-6)."""
    U = Utilities(downtime_cost=downtime_cost)
    return analyse(evidence, U, congestion_high=congestion_high)["inspect"]


def sweep_downtime(evidence: Dict[str, bool], costs: List[float], U: Utilities = Utilities()):
    a = analyse(evidence, U)
    return [{"downtime_cost": c, "eu_act_now": a["eu_act_now"],
             "eu_inspect_first": a["eu_with_info"] - c,
             "decision": "inspect first" if a["vpi"] > c else a["act_now"]} for c in costs], a["vpi"]
