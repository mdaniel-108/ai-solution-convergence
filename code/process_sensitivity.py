"""sensitivity analysis for the five process contrasts of RQ4. Standard library only.

The primary test is the exact sign-flip test of the median per-problem difference (mechanism_paths.py). Its
smallest attainable two-sided p-value is 2^-(P-1)/2 for P distinct nonzero differences (0.0156 for 13 problems,
0.0313 for 11), so after Holm over five contrasts it cannot fall below 0.078. As a sensitivity analysis, this script
recomputes each contrast from the saved per-problem differences with (a) the exact sign-flip test of the mean
difference (all 2^P sign assignments) and (b) the exact two-sided sign test (zeros dropped), each with Holm over the
five contrasts. The primary median test is unchanged.

  python -I code/process_sensitivity.py [RESULTS_DIR]
Reads RESULTS_DIR/mechanism_paths/summary.json; writes RESULTS_DIR/mechanism_paths/sensitivity.json.
"""
from __future__ import annotations

import itertools
import json
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
KEYS = ["C_first_answer_vs_answer_in_hand", "D_incorrect_vs_correct_answers", "D_correct_answers_vs_accepted",
        "A_first_rejected_vs_accepted", "B_last_rejected_vs_accepted"]


def flip_p(d, stat):
    obs = abs(stat(d))
    hit = sum(abs(stat([x * s for x, s in zip(d, signs)])) >= obs - 1e-12
              for signs in itertools.product((1, -1), repeat=len(d)))
    return hit / 2 ** len(d)


def sign_test(d):
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def main():
    s = json.loads((RES / "mechanism_paths" / "summary.json").read_text(encoding="utf-8"))
    rows = []
    for k in KEYS:
        d = s[k]["per_problem_differences_sorted"]
        rows.append(dict(contrast=k, problems=len(d), mean=round(st.mean(d), 4), median=round(st.median(d), 4),
                         higher=sum(x > 0 for x in d), lower=sum(x < 0 for x in d), zero=sum(x == 0 for x in d),
                         median_flip_p=s[k]["signflip_p_exact"], mean_flip_p=flip_p(d, st.mean),
                         sign_test_p=sign_test(d)))
    for name in ("mean_flip_p", "sign_test_p"):
        for r, h in zip(rows, holm([r[name] for r in rows])):
            r[name.replace("_p", "_holm")] = round(h, 4)
            r[name] = round(r[name], 5)
    out = dict(contrasts=rows, note="Sensitivity analysis; the primary test is the exact median sign-flip test. "
               "Per-problem differences as saved (six decimals). Holm over the five contrasts within each test.")
    (RES / "mechanism_paths" / "sensitivity.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
