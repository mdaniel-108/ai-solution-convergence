"""Recompute the main results from the code-free tables in data/ and compare them with results/.

Standard library only. Primary measure (#1): fine-tuned UniXcoder embedding, anonymised and template-stripped
code, cosine similarity, same-language pairs.

  python reproduce/reproduce.py

Checks
  RQ2  field gap: median problem similarity, PCK 2026 vs pre-AI CodeNet, and the length-adjusted coefficient
  RQ3  AOJ before/after (challenge and course): primary median change, bootstrap CI, sign-flip p,
       experience reweighting and returning solvers
  RQ4  answers in hand vs accepted submissions (median, problems with answers more alike, sign-flip p) and
       same vs different provider / model alias (difference and pair counts)
"""
from __future__ import annotations

import bisect
import collections
import csv
import gzip
import json
import math
import random
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, RES = ROOT / "data", ROOT / "results"
FAIL = []


def check(label, got, want, tol):
    ok = got is not None and want is not None and abs(got - want) <= tol
    if not ok:
        FAIL.append(label)
    print(f"  {'ok ' if ok else 'DIFF'} {label}: {got} (results: {want})")


def signflip(d, reps=20000, seed=1):
    rng = random.Random(seed)
    obs = abs(st.median(d))
    return (1 + sum(abs(st.median([x if rng.random() < .5 else -x for x in d])) >= obs for _ in range(reps))) / (1 + reps)


def boot(d, reps=5000, seed=1):
    rng = random.Random(seed)
    m = sorted(st.median(rng.choices(d, k=len(d))) for _ in range(reps))
    return [m[int(.025 * reps)], m[int(.975 * reps)]]


def wmean(pairs, w=None):
    if not pairs:
        return None
    if w is None:
        return st.mean(s for _, _, s in pairs)
    ws = [w[a] * w[b] for a, b, _ in pairs]
    return sum(x * s for x, (_, _, s) in zip(ws, pairs)) / sum(ws) if sum(ws) > 0 else None


def rq3(which):
    print(f"RQ3 AOJ {which}")
    sol = list(csv.DictReader(open(DATA / f"aoj_{which}_solutions.csv", encoding="utf-8")))
    info = {(r["problem"], r["solution"]): r for r in sol}
    pairs = collections.defaultdict(list)
    with gzip.open(DATA / f"aoj_{which}_pairs.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            pairs[(r["problem"], r["side"])].append((r["solution_a"], r["solution_b"], float(r["similarity"])))
    probs = sorted({r["problem"] for r in sol})
    d = [wmean(pairs[(p, "after")]) - wmean(pairs[(p, "before")]) for p in probs]
    want = json.loads((RES / f"aoj_same_problem/{which}/summary.json").read_text(encoding="utf-8"))
    check("problems", len(d), want["primary"]["problems"], 0)
    check("median change", round(st.median(d), 4), want["primary"]["median_delta"], 0.0002)
    ci = boot(d)
    check("CI low", round(ci[0], 4), want["primary"]["ci95"][0], 0.0003)
    check("CI high", round(ci[1], 4), want["primary"]["ci95"][1], 0.0003)
    # similarities are rounded to four decimals in data/, which shifts the observed median slightly; the median
    # sign-flip p is a step function of that value, so it is checked to 0.02
    check("sign-flip p", round(signflip(d), 4), want["primary"]["p"], 0.02)
    # experience reweighting: after side weighted to the before side's experience quintiles
    bexp = sorted(int(r["prior_solved"]) for r in sol if r["side"] == "before")
    qs = [bexp[int(len(bexp) * q / 5)] for q in range(1, 5)]
    binof = lambda e: bisect.bisect_right(qs, e)  # noqa: E731
    bs = collections.Counter(binof(int(r["prior_solved"])) for r in sol if r["side"] == "before")
    as_ = collections.Counter(binof(int(r["prior_solved"])) for r in sol if r["side"] == "after")
    nb, na = sum(bs.values()), sum(as_.values())
    wq = {b: (bs[b] / nb) / (as_[b] / na) if as_[b] else 0.0 for b in range(5)}
    dx, dr = [], []
    for p in probs:
        w = {r["solution"]: wq[binof(int(r["prior_solved"]))] for r in sol if r["problem"] == p and r["side"] == "after"}
        dx.append(wmean(pairs[(p, "after")], w) - wmean(pairs[(p, "before")]))
        ret = {s for (q, s), r in info.items() if q == p and r["side"] == "after" and r["returning"] == "1"}
        if len(ret) >= 10:
            a2 = [t for t in pairs[(p, "after")] if t[0] in ret and t[1] in ret]
            if a2:
                dr.append(wmean(a2) - wmean(pairs[(p, "before")]))
    check("experience-reweighted median", round(st.median(dx), 4), want["population_shift"]["experience_reweighted"]["median_delta"], 0.0003)
    check("returning-solver problems", len(dr), want["population_shift"]["returning_solvers"]["problems"], 0)
    check("returning-solver median", round(st.median(dr), 4), want["population_shift"]["returning_solvers"]["median_delta"], 0.0003)


def field():
    items = {r["item"]: r for r in csv.DictReader(open(DATA / "field_items.csv", encoding="utf-8"))}
    pairs = collections.defaultdict(list)
    with gzip.open(DATA / "field_pairs.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            a, b = items[r["item_a"]], items[r["item_b"]]
            pairs[(a["group"], a["problem"])].append((r["item_a"], r["item_b"], float(r["similarity"])))
    want = json.loads((RES / "field_validated/summary.json").read_text(encoding="utf-8"))
    g1 = want["c1_grid"][0]
    print("RQ2 field gap (PCK 2026 vs pre-AI CodeNet)")
    per = []
    for (grp, p), lst in sorted(pairs.items()):
        if grp in ("PCK2026_submission_C1", "CodeNet"):
            toks = sorted(int(r["tokens"]) for r in items.values() if r["group"] == grp and r["problem"] == p)
            per.append((grp == "PCK2026_submission_C1", wmean(lst), math.log(st.median(toks) + 1)))
    a = [s for g, s, _ in per if g]
    b = [s for g, s, _ in per if not g]
    check("PCK 2026 median", round(st.median(a), 4), g1["pck_median"], 0.0002)
    check("CodeNet median", round(st.median(b), 4), g1["codenet_median"], 0.0002)
    # OLS: S ~ 1 + log(1 + median tokens) + PCK
    X = [(1.0, L, float(g)) for g, _, L in per]
    y = [s for _, s, _ in per]
    beta = ols(X, y)
    check("length-adjusted effect", round(beta[2], 4), g1["length_adjusted_pck_effect"], 0.0003)
    print("RQ4 answers in hand vs accepted submissions")
    m = want["mechanism_and_source"]["#1 tuned|anon_stripped|none"]
    d, subs_all, ans_all = [], [], []
    for p in sorted({r["problem"] for r in items.values() if r["group"] == "PCK2026_answer"}):
        users = {r["participant"] for r in items.values() if r["group"] == "PCK2026_answer" and r["problem"] == p}
        sp = [t for t in pairs[("PCK2026_submission", p)]
              if items[t[0]]["participant"] in users and items[t[1]]["participant"] in users]
        ap = pairs[("PCK2026_answer", p)]
        if sp and ap:
            s_, a_ = wmean(sp), wmean(ap)
            subs_all.append(s_)
            ans_all.append(a_)
            d.append(a_ - s_)
    check("submissions median", round(st.median(subs_all), 4), m["mechanism"]["submissions_same_people_median"], 0.0002)
    check("answers median", round(st.median(ans_all), 4), m["mechanism"]["answers_median"], 0.0002)
    check("problems with answers more alike", sum(x > 0 for x in d), m["mechanism"]["problems_answers_more_alike"], 0)
    check("sign-flip p", round(signflip(d), 4), m["mechanism"]["signflip_p"], 0.002)
    print("RQ4 same vs different provider / model alias")
    for col, key in (("provider", "provider"), ("model_alias", "model_alias")):
        same, diff = [], []
        for (grp, p), lst in pairs.items():
            if grp != "PCK2026_submission":
                continue
            for x, y_, s in lst:
                la, lb = items[x][col], items[y_][col]
                if "none" in (la, lb):
                    continue
                (same if la == lb else diff).append(s)
        check(f"{col}: same minus different", round(st.mean(same) - st.mean(diff), 4), m[key]["same_minus_different"], 0.0002)
        check(f"{col}: same pairs", len(same), m[key]["same_pairs"], 0)
        check(f"{col}: different pairs", len(diff), m[key]["different_pairs"], 0)


def ols(X, y):
    k = len(X[0])
    A = [[sum(r[i] * r[j] for r in X) for j in range(k)] for i in range(k)]
    b = [sum(r[i] * v for r, v in zip(X, y)) for i in range(k)]
    for c in range(k):  # Gauss-Jordan
        piv = max(range(c, k), key=lambda r: abs(A[r][c]))
        A[c], A[piv], b[c], b[piv] = A[piv], A[c], b[piv], b[c]
        for r in range(k):
            if r != c:
                f = A[r][c] / A[c][c]
                A[r] = [x - f * z for x, z in zip(A[r], A[c])]
                b[r] -= f * b[c]
    return [b[i] / A[i][i] for i in range(k)]


if __name__ == "__main__":
    field()
    for which in ("challenge", "course"):
        rq3(which)
    print("\nall checks passed" if not FAIL else f"\n{len(FAIL)} check(s) differ: {FAIL}")
