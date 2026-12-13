"""PCK 2026 median of measure #1 placed on the AOJ challenge per-problem distributions (plan section 7).

Descriptive only, no test. Reads committed aggregates: field_validated/summary.json (C1 grid, measure #1) and
aoj_same_problem/challenge/per_problem_primary.csv. Writes aoj_same_problem/challenge/pck2026_position.json.

  python -I code/pck2026_position.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1] / "results"


def main():
    m1 = next(g for g in json.load(open(RES / "field_validated" / "summary.json", encoding="utf-8"))["c1_grid"]
              if g["measure"] == 1)
    pck = m1["pck_median"]
    rows = list(csv.DictReader(open(RES / "aoj_same_problem" / "challenge" / "per_problem_primary.csv",
                                    encoding="utf-8")))
    aoj = {}
    for label, sel in (("all", rows), ("PCK", [r for r in rows if r["kind"] == "PCK"])):
        b = np.array([float(r["sim_before"]) for r in sel])
        a = np.array([float(r["sim_after"]) for r in sel])
        aoj[label] = dict(problems=len(sel),
                          before_median=round(float(np.median(b)), 4), after_median=round(float(np.median(a)), 4),
                          before_q90=round(float(np.quantile(b, 0.9, method="lower")), 4), after_q90=round(float(np.quantile(a, 0.9, method="lower")), 4),
                          before_max=round(float(b.max()), 4), after_max=round(float(a.max()), 4),
                          share_before_below_pck2026=round(float((b < pck).mean()), 4),
                          share_after_below_pck2026=round(float((a < pck).mean()), 4))
    out = dict(pck2026_median_measure1=pck, codenet_pck_origin_median=m1["codenet_median"], aoj=aoj,
               note="Plan §7, descriptive only, no test. PCK 2026 median of measure #1 (field_validated, groups "
                    "of up to 21) placed on the AOJ challenge per-problem distributions (groups of up to 25 per side). "
                    "Different problems; group sizes differ. Aggregates only.")
    (RES / "aoj_same_problem" / "challenge" / "pck2026_position.json").write_text(json.dumps(out, indent=1),
                                                                                    encoding="utf-8")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
