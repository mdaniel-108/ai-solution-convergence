"""two derived results from committed aggregate outputs (no code, no embeddings).

1. Direction of the AOJ specification results by measure group: for each study, the share of specifications
   whose 95% interval lies entirely above zero or entirely below zero, for (a) validated measures on the
   template-stripped view (#1, #2, #14, #15), (b) validated measures that keep template code (#3, #4,
   anonymized view), and (c) measures that are not validated (AUC < 0.7).
2. Dilution bound: the share q of after-side solvers that would have to resemble the PCK 2026 session for
   the median change to exceed the upper confidence limit U of the AOJ challenge study. With the set
   similarity a mean over pairs, a share q of converged solvers whose similarity to each other is raised by
   the field gap G changes the set similarity by
       (i)  q^2 * G            if their similarity to the other solvers is unchanged, or
       (ii) q * G              if it is raised by G/2 (half of the gap),
   so U is exceeded once q > sqrt(U/G) in (i) and q > U/G in (ii).

  python -I code/measure_bias_and_bound.py
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "measure_bias_and_bound"

GROUPS = {"validated_stripped": {"1", "2", "14", "15"}, "validated_template_kept": {"3", "4"}}


def direction(study):
    rows = [r for r in csv.DictReader(open(RES / "aoj_same_problem" / study / "specification_curve.csv",
                                           encoding="utf-8")) if r["median_delta"] not in ("", "nan")]
    out = {}
    for name in ("validated_stripped", "validated_template_kept", "not_validated"):
        if name == "not_validated":
            g = [r for r in rows if r["validated"] != "True"]
        else:
            g = [r for r in rows if r["measure"] in GROUPS[name]]
        above = sum(float(r["ci_low"]) > 0 for r in g)
        below = sum(float(r["ci_high"]) < 0 for r in g)
        out[name] = dict(specifications=len(g), interval_above_zero=above, interval_below_zero=below,
                         share_above=round(above / len(g), 4), share_below=round(below / len(g), 4))
    return out


def bound():
    field = json.load(open(RES / "field_validated" / "summary.json", encoding="utf-8"))
    g = next(r for r in field["c1_grid"] if r["measure"] == 1)["diff"]
    res = {}
    for study in ("challenge", "course"):
        u = json.load(open(RES / "aoj_same_problem" / study / "summary.json", encoding="utf-8"))["primary"]["ci95"][1]
        res[study] = dict(field_gap=g, upper_limit=u,
                          q_max_cross_pairs_unchanged=round(math.sqrt(u / g), 4),
                          q_max_cross_pairs_half_gap=round(u / g, 4))
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = dict(direction={st: direction(st) for st in ("challenge", "course")}, dilution_bound=bound(),
             note="Derived from committed aggregates (specification_curve.csv, summary.json); measure #1.")
    (OUT / "summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
