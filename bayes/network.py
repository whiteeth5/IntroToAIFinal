"""Package-quality Bayes' net for the warehouse (Option 4), plus the camera node.

All variables are binary (True / False).

    HandlingRoughness ──► DamagedItem ──► BarcodeScanFail
                               │
                               ├──► WeightScaleDeviation ◄── ConveyorJam ──► MotorTempHigh
                               │                                  ▲
                               └──► CameraFlagsDamage             └─ prior depends on aisle congestion

Hidden causes: DamagedItem, ConveyorJam.  Noisy evidence: WeightScaleDeviation,
BarcodeScanFail, MotorTempHigh.  Two-parent node: WeightScaleDeviation.
CameraFlagsDamage is the costly optional observation used by the decision network.
The 6 core nodes form the Bayes' net; the camera makes 7 in the decision network.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from shared.config import config_defaults
from .factors import Factor, enumerate_query, variable_elimination

R, D, J, W, B, M, C = ("HandlingRoughness", "DamagedItem", "ConveyorJam",
                       "WeightScaleDeviation", "BarcodeScanFail", "MotorTempHigh",
                       "CameraFlagsDamage")
CORE_NODES = (R, D, J, W, B, M)


@dataclass(frozen=True)
@config_defaults("bayes.cpts")   # values: config.toml [bayes.cpts]
class CPTs:
    """P(node = True | parents). One line of justification each (see decision log)."""
    p_rough: float = 0.30                 # ~30% of picks are rushed / rough handling
    p_damage_rough: float = 0.15          # rough handling damages 15% of items
    p_damage_smooth: float = 0.03         # baseline damage rate 3%
    p_jam_low_congestion: float = 0.05    # conveyor jams on 5% of packages
    p_jam_high_congestion: float = 0.20   # 4x more when the aisles are congested
    p_weight_dev: Tuple[float, float, float, float] = (0.05, 0.40, 0.80, 0.90)
    #   (D, J) = (F,F), (F,T), (T,F), (T,T): a jam can make the scale misread too
    p_barcode_fail_damaged: float = 0.40  # crushed labels often fail to scan
    p_barcode_fail_ok: float = 0.05       # ordinary misreads
    p_motor_hot_jam: float = 0.80         # a jammed motor runs hot
    p_motor_hot_ok: float = 0.10
    camera_sensitivity: float = 0.95      # P(camera flags | damaged)
    camera_specificity: float = 0.98      # P(no flag | not damaged)


def _cpt(child: str, parents: Sequence[str], p_true: Sequence[float]) -> Factor:
    """p_true lists P(child=True | parents) over parent assignments in binary order
    (first parent is the most significant bit)."""
    k = len(parents)
    t = np.zeros((2,) * (k + 1))
    for i, p in enumerate(p_true):
        idx = tuple((i >> (k - 1 - b)) & 1 for b in range(k))
        t[idx + (0,)] = 1 - p
        t[idx + (1,)] = p
    return Factor(tuple(parents) + (child,), t)


def build_factors(cpts: CPTs = CPTs(), congestion_high: bool = False,
                  with_camera: bool = False) -> List[Factor]:
    p_jam = cpts.p_jam_high_congestion if congestion_high else cpts.p_jam_low_congestion
    fs = [
        _cpt(R, [], [cpts.p_rough]),
        _cpt(D, [R], [cpts.p_damage_smooth, cpts.p_damage_rough]),
        _cpt(J, [], [p_jam]),
        _cpt(W, [D, J], list(cpts.p_weight_dev)),
        _cpt(B, [D], [cpts.p_barcode_fail_ok, cpts.p_barcode_fail_damaged]),
        _cpt(M, [J], [cpts.p_motor_hot_ok, cpts.p_motor_hot_jam]),
    ]
    if with_camera:
        fs.append(_cpt(C, [D], [1 - cpts.camera_specificity, cpts.camera_sensitivity]))
    return fs


def query(factors: List[Factor], var: str, evidence: Dict[str, bool]) -> float:
    """P(var = True | evidence) by Variable Elimination."""
    return float(variable_elimination(factors, var, evidence)[0][1])


def cpt_table(cpts: CPTs = CPTs()) -> List[Tuple[str, str, float]]:
    """(node, parent assignment, P(True)) rows for the report."""
    rows = []
    for f in build_factors(cpts, with_camera=True):
        child, parents = f.vars[-1], f.vars[:-1]
        for idx in np.ndindex(*(2,) * len(parents)):
            cond = ", ".join(f"{p}={'T' if v else 'F'}" for p, v in zip(parents, idx)) or "(prior)"
            rows.append((child, cond, float(f.table[idx + (1,)])))
    return rows


def sample_evidence(rng, cpts: CPTs = CPTs(), congestion_high: bool = False) -> Dict[str, bool]:
    """Forward-sample one package (for the integrated loop). Returns every node,
    including the hidden ones; the loop shows the agent only the evidence nodes."""
    p_jam = cpts.p_jam_high_congestion if congestion_high else cpts.p_jam_low_congestion
    r = rng.random() < cpts.p_rough
    d = rng.random() < (cpts.p_damage_rough if r else cpts.p_damage_smooth)
    j = rng.random() < p_jam
    w = rng.random() < cpts.p_weight_dev[2 * d + j]
    b = rng.random() < (cpts.p_barcode_fail_damaged if d else cpts.p_barcode_fail_ok)
    m = rng.random() < (cpts.p_motor_hot_jam if j else cpts.p_motor_hot_ok)
    c = rng.random() < (cpts.camera_sensitivity if d else 1 - cpts.camera_specificity)
    return {R: r, D: d, J: j, W: w, B: b, M: m, C: c}
