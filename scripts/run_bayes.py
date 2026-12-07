"""Component 5 (Bayes' net + VPI): CPTs, VE vs enumeration, VPI and the downtime sweep.

    python -m scripts.run_bayes

Writes everything to results/bayes/.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from bayes.decision import Utilities, analyse, sweep_downtime
from bayes.factors import enumerate_query, variable_elimination
from bayes.network import B, D, J, M, W, build_factors, cpt_table

QUERIES = [
    ("P(Damaged | ScaleDev)", D, {W: True}),
    ("P(Damaged | ScaleDev, MotorHot)  [explaining away]", D, {W: True, M: True}),
    ("P(Jam | ScaleDev, MotorHot)", J, {W: True, M: True}),
    ("P(Damaged | BarcodeFail)", D, {B: True}),
    ("P(Jam | BarcodeFail, MotorHot)", J, {B: True, M: True}),
]
SCENARIOS = [
    ("no evidence", {}),
    ("BarcodeScanFail", {B: True}),
    ("WeightScaleDeviation", {W: True}),
    ("BarcodeScanFail + WeightScaleDeviation", {B: True, W: True}),
]


def main(out="results/bayes"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    with (out / "cpts.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node", "given", "P(node=True)"])
        w.writerows(cpt_table())

    fs = build_factors()
    print("Variable Elimination vs brute-force enumeration:")
    rows = []
    for name, q, e in QUERIES:
        ve, st = variable_elimination(fs, q, e)
        en = enumerate_query(fs, q, e)
        rows.append({"query": name, "VE": ve[1], "enumeration": en[1],
                     "abs_diff": abs(ve[1] - en[1]), "elim_order": " > ".join(st.order),
                     "max_factor_vars": st.max_factor_vars})
        print(f"  {name:52s} VE={ve[1]:.6f}  enum={en[1]:.6f}  order={st.order}")
    with (out / "ve_vs_enumeration.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    U = Utilities()
    print(f"\nVPI(CameraInspection), downtime cost ${U.downtime_cost:g}:")
    vpi_rows = []
    for name, e in SCENARIOS:
        a = analyse(e, U)
        vpi_rows.append({"evidence": name, "P(damaged)": a["p_damaged"], "act_now": a["act_now"],
                         "EU_act_now": a["eu_act_now"], "EU_with_camera": a["eu_with_info"],
                         "VPI": a["vpi"], "decision_at_$5": a["decision"]})
        print(f"  {name:40s} P(D)={a['p_damaged']:.3f}  now={a['act_now']:7s} "
              f"VPI=${a['vpi']:.2f}  -> {a['decision']}")
    with (out / "vpi.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(vpi_rows[0].keys()))
        w.writeheader()
        w.writerows(vpi_rows)
    (out / "summary.json").write_text(json.dumps({"queries": rows, "vpi": vpi_rows,
                                                  "utilities": vars(U)}, indent=2))
    plot_sweep(out / "vpi_sweep.png")
    print(f"\nSaved to {out}/")


def plot_sweep(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    costs = list(np.linspace(0, 30, 121))
    panels = [("No evidence", {}), ("After BarcodeScanFail", {B: True})]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for ax, (title, e) in zip(axes, panels):
        rows, vpi = sweep_downtime(e, costs)
        a = analyse(e)
        ax.plot(costs, [r["eu_act_now"] for r in rows], color="#1f77b4",
                label=f"act now ({a['act_now']})")
        ax.plot(costs, [r["eu_inspect_first"] for r in rows], color="#d62728",
                label="inspect first, then act")
        ax.axvline(vpi, ls="--", c="gray")
        ax.annotate(f"flip at ${vpi:.2f}\n(= VPI)", xy=(vpi, a["eu_act_now"]),
                    xytext=(vpi + 2, a["eu_act_now"] - 7), fontsize=9,
                    arrowprops=dict(arrowstyle="->", color="gray"))
        ax.axvspan(0, vpi, color="#d62728", alpha=0.06)
        ax.set(title=f"{title}: P(damaged) = {a['p_damaged']:.2f}",
               xlabel="line downtime cost of CameraInspection ($)",
               ylabel="expected utility ($)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("When is pausing the line for CameraInspection worth it?  (shaded: inspect)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
