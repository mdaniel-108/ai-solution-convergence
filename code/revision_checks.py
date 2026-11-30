"""revision checks on the code-free similarity tables (primary measure #1). Standard library only.

Reads the pseudonymised tables written by export_release.py and the aggregate per-problem outputs:
  (a) distribution of per-problem changes at the real cut (challenge, course) next to the pre-AI fake cuts;
  (b) equal-duration after window (solutions up to calendar year 2025, i.e. December 2022 - December 2025);
  (c) field gap (RQ2): bootstrap CIs for the median gap and the length-adjusted coefficient, Freedman-Lane
      residual permutation for the coefficient, language-matched gaps (C/C++ only; C++ only; Java only);
  (d) PCK 2026 participant x problem bootstrap of the PCK 2026 median (crossed dependence on the PCK side);
  (e) PCK 2026 against AOJ challenge problems matched on origin and length (before side);
  (f) source (RQ4): problem- and participant-bootstrap CIs for the provider and alias differences, and the
      provider and alias distribution.
Output: results/revision/summary.json (aggregates only).

  python -I code/revision_checks.py DATA_DIR RESULTS_DIR
"""
from __future__ import annotations

import collections
import csv
import gzip
import json
import math
import random
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "revision"
B = 5000


def rd(x, k=4):
    return None if x is None else round(x, k)


def q(v, p):
    v = sorted(v)
    i = (len(v) - 1) * p
    lo, hi = math.floor(i), math.ceil(i)
    return v[lo] + (v[hi] - v[lo]) * (i - lo)


def ci(v):
    return [rd(q(v, 0.025)), rd(q(v, 0.975))]


def signflip(d, reps=20000, seed=1):
    rng = random.Random(seed)
    obs = abs(st.median(d))
    hit = sum(abs(st.median([x if rng.random() < 0.5 else -x for x in d])) >= obs - 1e-12 for _ in range(reps))
    return (1 + hit) / (1 + reps)


def boot_median(d, seed=2):
    rng = random.Random(seed)
    return ci([st.median(rng.choices(d, k=len(d))) for _ in range(B)])


def trimmed(v, f=0.1):
    v = sorted(v)
    k = int(len(v) * f)
    return st.mean(v[k:len(v) - k])


def distribution(d):
    return dict(n=len(d), median=rd(st.median(d)), mean=rd(st.mean(d)), trimmed_mean_10=rd(trimmed(d)),
                q05=rd(q(d, .05)), q25=rd(q(d, .25)), q75=rd(q(d, .75)), q95=rd(q(d, .95)),
                abs_q95=rd(q([abs(x) for x in d], .95)),
                share_above_002=rd(sum(x > .02 for x in d) / len(d), 3), share_below_m002=rd(sum(x < -.02 for x in d) / len(d), 3),
                share_above_005=rd(sum(x > .05 for x in d) / len(d), 3), share_below_m005=rd(sum(x < -.05 for x in d) / len(d), 3))


# ------------------------------------------------------------------ OLS with three columns
def ols(X, y):
    k = len(X[0])
    A = [[sum(r[i] * r[j] for r in X) for j in range(k)] for i in range(k)]
    b = [sum(r[i] * t for r, t in zip(X, y)) for i in range(k)]
    for c in range(k):  # Gauss-Jordan
        p = max(range(c, k), key=lambda r: abs(A[r][c]))
        A[c], A[p], b[c], b[p] = A[p], A[c], b[p], b[c]
        for r in range(k):
            if r != c:
                f = A[r][c] / A[c][c]
                A[r] = [a - f * x for a, x in zip(A[r], A[c])]
                b[r] -= f * b[c]
    return [b[i] / A[i][i] for i in range(k)]


# ------------------------------------------------------------------ (a), (b) AOJ
def aoj(res, data, which):
    per = list(csv.DictReader(open(res / "aoj_same_problem" / which / "per_problem_primary.csv", encoding="utf-8")))
    d = [float(r["delta"]) for r in per]
    out = dict(real_cut=distribution(d))
    if which == "challenge":
        by = collections.defaultdict(list)
        for r in per:
            by[r["kind"]].append(float(r["delta"]))
        out["by_kind"] = {k: dict(n=len(v), median=rd(st.median(v)), q25=rd(q(v, .25)), q75=rd(q(v, .75)))
                          for k, v in sorted(by.items())}
        plc = collections.defaultdict(list)
        for r in csv.DictReader(open(res / "codenet_checks" / "placebo_per_problem_1.csv", encoding="utf-8")):
            plc[r["cut"]].append(float(r["late"]) - float(r["early"]))
        out["fake_cuts_same_problems"] = {c: distribution(v) for c, v in sorted(plc.items())}
    # (b) equal-duration after window: after-side solutions up to 2025
    sol = {(r["problem"], r["solution"]): r for r in csv.DictReader(open(data / f"aoj_{which}_solutions.csv", encoding="utf-8"))}
    keep = collections.defaultdict(set)
    for (p, s), r in sol.items():
        if r["side"] == "before" or int(r["year"]) <= 2025:
            keep[(p, r["side"])].add(s)
    acc = collections.defaultdict(list)
    with gzip.open(data / f"aoj_{which}_pairs.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            k = (r["problem"], r["side"])
            if r["solution_a"] in keep[k] and r["solution_b"] in keep[k]:
                acc[k].append(float(r["similarity"]))
    d3 = []
    for p in sorted({p for p, _ in acc}):
        if len(keep[(p, "after")]) >= 15 and acc.get((p, "after")) and acc.get((p, "before")):
            d3.append(st.mean(acc[(p, "after")]) - st.mean(acc[(p, "before")]))
    out["after_window_to_2025"] = dict(problems=len(d3), median=rd(st.median(d3)), ci95=boot_median(d3),
                                       signflip_p=rd(signflip(d3), 3))
    # (b') after window of exactly the before window's length (36 months, to 29 Nov 2025; column after_36m)
    if all(r.get("after_36m") in ("0", "1") for r in sol.values()):
        keep36 = collections.defaultdict(set)
        for (p, s), r in sol.items():
            if r["after_36m"] == "1":
                keep36[(p, r["side"])].add(s)
        acc36 = collections.defaultdict(list)
        with gzip.open(data / f"aoj_{which}_pairs.csv.gz", "rt", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                k = (r["problem"], r["side"])
                if r["solution_a"] in keep36[k] and r["solution_b"] in keep36[k]:
                    acc36[k].append(float(r["similarity"]))
        d36 = [st.mean(acc36[(p, "after")]) - st.mean(acc36[(p, "before")]) for p in sorted({p for p, _ in acc36})
               if len(keep36[(p, "after")]) >= 15 and acc36.get((p, "after")) and acc36.get((p, "before"))]
        out["after_window_36_months"] = dict(problems=len(d36), median=rd(st.median(d36)), ci95=boot_median(d36),
                                             signflip_p=rd(signflip(d36), 3),
                                             excluded_after_solutions=sum(r["after_36m"] == "0" for r in sol.values()))
    out["yearly"] = yearly(sol, data, which)
    return out, per, sol


YEAR_BINS = ["2020", "2021", "2022", "2023", "2024", "2025", "2026"]
YEAR_REF = "2021"
YEAR_MIN = 5


def year_bin(r):
    """Calendar-year bin; the post-cut weeks of December 2022 join 2023, so no bin spans the cut."""
    y = r["year"]
    if y == "2022" and r["side"] == "after":
        return "2023"
    return y if y in YEAR_BINS else None


def yearly(sol, data, which):
    """(g) Change by year: per problem, mean similarity of same-year pairs minus that of the reference year
    (2021, the last full year before the cut); median over problems with at least YEAR_MIN solutions in both bins,
    problem-bootstrap 95% CI. Pairs exist only within a side, so no pair crosses the cut."""
    yb = {k: year_bin(r) for k, r in sol.items()}
    n = collections.Counter((p, yb[(p, s)]) for (p, s) in sol if yb[(p, s)])
    acc = collections.defaultdict(list)
    with gzip.open(data / f"aoj_{which}_pairs.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            p = r["problem"]
            a, b = yb.get((p, r["solution_a"])), yb.get((p, r["solution_b"]))
            if a and a == b:
                acc[(p, a)].append(float(r["similarity"]))
    probs = sorted({p for p, _ in acc})
    out = dict(reference=YEAR_REF, min_solutions=YEAR_MIN, bins={})
    for y in YEAR_BINS:
        if y == YEAR_REF:
            continue
        d = [st.mean(acc[(p, y)]) - st.mean(acc[(p, YEAR_REF)]) for p in probs
             if n[(p, y)] >= YEAR_MIN and n[(p, YEAR_REF)] >= YEAR_MIN and acc.get((p, y)) and acc.get((p, YEAR_REF))]
        out["bins"][y] = dict(problems=len(d), median=rd(st.median(d)) if d else None,
                              ci95=boot_median(d) if len(d) >= 5 else None)
    return out


# ------------------------------------------------------------------ field tables
def load_field(data):
    items = {r["item"]: r for r in csv.DictReader(open(data / "field_items.csv", encoding="utf-8"))}
    pairs = []
    with gzip.open(data / "field_pairs.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            pairs.append((r["item_a"], r["item_b"], float(r["similarity"])))
    return items, pairs


def field_cells(items, pairs, groups, langs=None):
    """Per (group, problem): mean pair similarity and median tokens."""
    cell = collections.defaultdict(list)
    for a, b, s in pairs:
        ia, ib = items[a], items[b]
        if ia["group"] in groups and (langs is None or ia["lang"] in langs):
            cell[(ia["group"], ia["problem"])].append(s)
    tok = collections.defaultdict(list)
    for r in items.values():
        if r["group"] in groups and (langs is None or r["lang"] in langs):
            tok[(r["group"], r["problem"])].append(int(r["tokens"]))
    return {k: (st.mean(v), st.median(tok[k])) for k, v in cell.items()}


def gap_stats(cells, gpck, gcn, seed=3):
    P = [v for (g, _), v in cells.items() if g == gpck]
    C = [v for (g, _), v in cells.items() if g == gcn]

    def gap(P, C):
        return st.median([s for s, _ in P]) - st.median([s for s, _ in C])

    def beta(P, C):
        X = [[1, 1, math.log1p(L)] for _, L in P] + [[1, 0, math.log1p(L)] for _, L in C]
        y = [s for s, _ in P] + [s for s, _ in C]
        return ols(X, y)

    rng = random.Random(seed)
    g0, b0 = gap(P, C), beta(P, C)[1]
    bg, bb = [], []
    for _ in range(B):
        Pr, Cr = rng.choices(P, k=len(P)), rng.choices(C, k=len(C))
        bg.append(gap(Pr, Cr))
        bb.append(beta(Pr, Cr)[1])
    # permutation of group labels for the median gap
    allc = P + C
    hit = 0
    for _ in range(20000):
        rng.shuffle(allc)
        hit += abs(gap(allc[:len(P)], allc[len(P):])) >= abs(g0) - 1e-12
    p_gap = (1 + hit) / 20001
    # Freedman-Lane: residuals of the reduced model (intercept + log length), permuted, added to its fit
    X = [[1, 1, math.log1p(L)] for _, L in P] + [[1, 0, math.log1p(L)] for _, L in C]
    y = [s for s, _ in P] + [s for s, _ in C]
    Xr = [[r[0], r[2]] for r in X]
    br = ols(Xr, y)
    fit = [br[0] + br[1] * r[1] for r in Xr]
    res = [t - f for t, f in zip(y, fit)]
    hit = 0
    for _ in range(20000):
        rng.shuffle(res)
        ys = [f + e for f, e in zip(fit, res)]
        hit += abs(ols(X, ys)[1]) >= abs(b0) - 1e-12
    return dict(problems_pck=len(P), problems_codenet=len(C), median_pck=rd(st.median([s for s, _ in P])),
                median_codenet=rd(st.median([s for s, _ in C])), gap=rd(g0), gap_ci95=ci(bg), gap_perm_p=rd(p_gap, 5),
                length_adjusted=rd(b0), length_adjusted_ci95=ci(bb), freedman_lane_p=rd((1 + hit) / 20001, 5))


def field(items, pairs):
    out = {}
    g = ("PCK2026_submission_C1", "CodeNet")
    out["all_languages"] = gap_stats(field_cells(items, pairs, g), *g)
    out["c_cpp_only"] = gap_stats(field_cells(items, pairs, g, {"c", "cpp"}), *g)
    out["cpp_only"] = gap_stats(field_cells(items, pairs, g, {"cpp"}), *g)
    jc = field_cells(items, pairs, g, {"java"})
    out["java_only_descriptive"] = dict(
        problems_pck=sum(k[0] == g[0] for k in jc), problems_codenet=sum(k[0] == g[1] for k in jc),
        median_pck=rd(st.median([v[0] for k, v in jc.items() if k[0] == g[0]])) if any(k[0] == g[0] for k in jc) else None,
        median_codenet=rd(st.median([v[0] for k, v in jc.items() if k[0] == g[1]])) if any(k[0] == g[1] for k in jc) else None)
    out["language_mix_items"] = {grp: dict(collections.Counter(r["lang"] for r in items.values() if r["group"] == grp))
                                 for grp in g}
    return out


# ------------------------------------------------------------------ (d) participant x problem bootstrap (PCK side)
def pck_crossed(items, pairs, seed=4):
    sub = {k: r for k, r in items.items() if r["group"] == "PCK2026_submission"}
    sim = {}
    for a, b, s in pairs:
        if a in sub and b in sub:
            sim[frozenset((a, b))] = s
    by = collections.defaultdict(list)  # problem -> [(participant, item, lang)]
    for k, r in sub.items():
        by[r["problem"]].append((r["participant"], k, r["lang"]))
    users = sorted({r["participant"] for r in sub.values()})
    probs = sorted(by)

    def med(us, ps):
        w = collections.Counter(us)
        vals = []
        for p in ps:
            m = [(u, i, l) for u, i, l in by[p] if u in w]
            num = den = 0.0
            for x in range(len(m)):
                for y in range(x + 1, len(m)):
                    (u1, i1, l1), (u2, i2, l2) = m[x], m[y]
                    if l1 == l2:
                        wt = w[u1] * w[u2]
                        num += wt * sim[frozenset((i1, i2))]
                        den += wt
            if den:
                vals.append(num / den)
        return st.median(vals) if vals else None

    rng = random.Random(seed)
    base = med(users, probs)
    bs = []
    for _ in range(2000):
        v = med(rng.choices(users, k=len(users)), rng.choices(probs, k=len(probs)))
        if v is not None:
            bs.append(v)
    return dict(median=rd(base), ci95_participants_x_problems=ci(bs), replicates=len(bs),
                note="pairs between copies of the same resampled participant are excluded; weights = multiplicities")


# ------------------------------------------------------------------ (e) matched AOJ challenge problems
def matched(per, sol, items, pairs):
    pck = field_cells(items, pairs, ("PCK2026_submission_C1",))
    pck = {p: v for (_, p), v in pck.items()}
    tok = collections.defaultdict(list)
    for (p, _), r in sol.items():
        if r["side"] == "before":
            tok[p].append(int(r["tokens"]))
    aoj = [(r["problem"], r["kind"], float(r["sim_before"]), st.median(tok[r["problem"]])) for r in per if tok[r["problem"]]]
    out = {}
    for label, pool in (("all_challenge", aoj), ("pck_origin", [a for a in aoj if a[1] == "PCK"])):
        pct, nn_gap = [], []
        for p, (s, L) in sorted(pck.items()):
            near = sorted(pool, key=lambda a: abs(math.log1p(a[3]) - math.log1p(L)))[:10]
            pct.append(sum(a[2] < s for a in near) / len(near))
            nn_gap.append(s - st.median(a[2] for a in near))
        out[label] = dict(pool=len(pool), pck_median_above_share=rd(sum(a[2] < st.median(v[0] for v in pck.values()) for a in pool) / len(pool), 3),
                          length_matched_10nn_median_percentile=rd(st.median(pct), 3),
                          length_matched_10nn_median_gap=rd(st.median(nn_gap)),
                          length_matched_10nn_problems_above_all_10=sum(x == 1.0 for x in pct), pck_problems=len(pct))
    out["note"] = ("AOJ tokens are the anonymised view, PCK 2026 tokens the stripped view (median share kept 1.00); "
                   "each PCK 2026 problem is matched to the 10 AOJ problems nearest in log median length, before side")
    return out


# ------------------------------------------------------------------ (f) source CIs
def source(items, pairs, seed=5):
    sub = {k: r for k, r in items.items() if r["group"] == "PCK2026_submission"}
    P = []
    for a, b, s in pairs:
        if a in sub and b in sub:
            ra, rb = sub[a], sub[b]
            P.append((ra["problem"], ra["participant"], rb["participant"], ra["provider"], rb["provider"],
                      ra["model_alias"], rb["model_alias"], s))
    out = dict(provider_items=dict(collections.Counter(r["provider"] for r in sub.values())),
               alias_items=dict(collections.Counter(r["model_alias"] for r in sub.values())))
    probs = sorted({x[0] for x in P})
    users = sorted({r["participant"] for r in sub.values()})
    for name, i, j in (("provider", 3, 4), ("alias", 5, 6)):
        Q = [x for x in P if x[i] != "none" and x[j] != "none"]

        def T(rows):
            same = [x[7] for x in rows if x[i] == x[j]]
            diff = [x[7] for x in rows if x[i] != x[j]]
            return st.mean(same) - st.mean(diff) if same and diff else None
        t0 = T(Q)
        rng = random.Random(seed)
        byp = collections.defaultdict(list)
        for x in Q:
            byp[x[0]].append(x)
        bp, bu = [], []
        for _ in range(B):
            rows = [x for p in rng.choices(probs, k=len(probs)) for x in byp[p]]
            v = T(rows)
            if v is not None:
                bp.append(v)
            w = collections.Counter(rng.choices(users, k=len(users)))
            rows = [x for x in Q for _ in range(w[x[1]] * w[x[2]]) if x[1] != x[2]]
            v = T(rows)
            if v is not None:
                bu.append(v)
        out[name] = dict(T=rd(t0), same_pairs=sum(x[i] == x[j] for x in Q), different_pairs=sum(x[i] != x[j] for x in Q),
                         ci95_problem_bootstrap=ci(bp), ci95_participant_bootstrap=ci(bu))
    return out


def main():
    data, res = Path(sys.argv[1]), Path(sys.argv[2])
    OUT.mkdir(parents=True, exist_ok=True)
    items, pairs = load_field(data)
    out = {}
    ch, per, sol = aoj(res, data, "challenge")
    co, _, _ = aoj(res, data, "course")
    out["aoj_challenge"], out["aoj_course"] = ch, co
    out["field"] = field(items, pairs)
    out["pck_crossed_bootstrap"] = pck_crossed(items, pairs)
    out["pck_vs_matched_aoj"] = matched(per, sol, items, pairs)
    out["source"] = source(items, pairs)
    out["note"] = "Primary measure #1 throughout; code-free pseudonymised tables only; see the module docstring"
    (OUT / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
