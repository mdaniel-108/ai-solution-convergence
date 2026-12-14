"""AOJ before/after change as a function of validation AUC, without the 0.7 label (TOSEM v9; mock review minor 2).

Reads the specification curves of the AOJ same-problem study. Per measure (15): validation AUC, median change of the
primary specification (all problems, >= 21 solvers, no adjustment), and the share of that measure's specifications
whose 95% interval lies above zero. Spearman correlations of AUC with both, per problem kind.

  python -I code/auc_continuous.py
"""
import csv
import json
from pathlib import Path

from scipy.stats import spearmanr

RES = Path(__file__).resolve().parents[1] / "results"
OUT = RES / "auc_continuous"


def main():
    out = {}
    for which in ("challenge", "course"):
        rows = [r for r in csv.DictReader(open(RES / "aoj_same_problem" / which / "specification_curve.csv",
                                               encoding="utf-8")) if r["median_delta"] not in ("", "None")]
        per = {}
        for r in rows:
            m = per.setdefault(int(r["measure"]), dict(auc=float(r["auc"]), specs=0, above=0, primary=None))
            m["specs"] += 1
            m["above"] += float(r["ci_low"]) > 0
            if (r["set"], r["threshold"], r["adjustment"]) == ("all", ">=21", "none"):
                m["primary"] = float(r["median_delta"])
        ms = sorted(per)
        auc = [per[m]["auc"] for m in ms]
        prim = [per[m]["primary"] for m in ms]
        share = [per[m]["above"] / per[m]["specs"] for m in ms]
        r1, p1 = spearmanr(auc, prim)
        r2, p2 = spearmanr(auc, share)
        out[which] = dict(
            measures={m: dict(auc=per[m]["auc"], primary_median_change=per[m]["primary"],
                              specs=per[m]["specs"], above_zero=per[m]["above"]) for m in ms},
            spearman_auc_primary_change=[round(r1, 3), round(p1, 4)],
            spearman_auc_share_above_zero=[round(r2, 3), round(p2, 4)])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for w in out:
        print(w, out[w]["spearman_auc_primary_change"], out[w]["spearman_auc_share_above_zero"])
        print({m: (v["auc"], v["primary_median_change"], f'{v["above_zero"]}/{v["specs"]}') for m, v in out[w]["measures"].items()})


if __name__ == "__main__":
    main()
