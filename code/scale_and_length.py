"""Scale, algorithm clusters and length checks for measure #1 (TOSEM v8; mock review M3 and M4).

Runs on the released code-free tables (data/ of the release repository, with the `windows` column) and on the
per-pair similarities of the algorithm-labelled samples (pairs_measure1.npz written by
algo_discrimination.py score with SC_ALGO_DUMP=1). No code and no model are needed.

  (1) scale: measure #1 similarity of same-algorithm and different-algorithm pairs within a problem (DivAlgo,
      strict contrast), and the field gap and the AOJ upper confidence limits in units of that difference.
  (2) algorithm clusters: average-linkage clusters of the solutions to a problem, cut at the similarity that best
      separates same-algorithm from different-algorithm pairs on DivAlgo; validity against the number of distinct
      algorithm labels (DivAlgo, agent-coded CodeNet sample); clusters per k solutions (rarefied) in the session
      vs pre-AI CodeNet and on AOJ before vs after.
  (3) length: field gap on single-window programs only and with CodeNet pairs reweighted to the length
      distribution of the PCK 2026 pairs; on pre-AI AOJ solutions (before side), whether pairs of multi-window
      programs are more alike than pairs of single-window programs of similar length (within-problem regression).

  SC_ALGO_WORK=work/algo python -I code/scale_and_length.py RELEASE_DATA_DIR
"""
import collections
import csv
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "scale_and_length"
ALGO = Path(os.environ["SC_ALGO_WORK"])
REPS = 2000
SUB = 200  # random subsamples per problem for the rarefied cluster count


def rd(x, k=4):
    return None if x is None else round(float(x), k)


def boot_median(d, seed=1):
    rng = np.random.default_rng(seed)
    d = np.asarray(d)
    m = [np.median(d[rng.integers(0, len(d), len(d))]) for _ in range(REPS)]
    return [rd(np.quantile(m, .025)), rd(np.quantile(m, .975))]


def signflip(d, reps=20000, seed=1):
    rng = np.random.default_rng(seed)
    d = np.asarray(d)
    obs = abs(np.median(d))
    s = rng.choice([-1, 1], size=(reps, len(d)))
    return rd((1 + (np.abs(np.median(s * d, axis=1)) >= obs - 1e-12).sum()) / (1 + reps), 5)


def two_group(y1, y0, seed=3):
    """median(y1) - median(y0) with a within-group problem bootstrap and a permutation p"""
    rng = np.random.default_rng(seed)
    y1, y0 = np.asarray(y1), np.asarray(y0)
    g = float(np.median(y1) - np.median(y0))
    bs = [np.median(rng.choice(y1, len(y1))) - np.median(rng.choice(y0, len(y0))) for _ in range(REPS)]
    z = np.r_[y1, y0]
    null = []
    for _ in range(20000):
        rng.shuffle(z)
        null.append(abs(np.median(z[:len(y1)]) - np.median(z[len(y1):])))
    return dict(group1_median=rd(np.median(y1)), group0_median=rd(np.median(y0)), gap=rd(g),
                ci95=[rd(np.quantile(bs, .025)), rd(np.quantile(bs, .975))],
                perm_p=rd((1 + sum(x >= abs(g) - 1e-12 for x in null)) / 20001, 5),
                problems=[len(y1), len(y0)])


# ------------------------------------------------------------------ clusters
def nclusters(S, cut):
    """average-linkage clusters of a similarity matrix, merged while the average similarity is >= cut"""
    n = len(S)
    if n < 2:
        return n, 1.0
    D = np.clip(1 - S, 0, None)
    np.fill_diagonal(D, 0)
    lab = fcluster(linkage(squareform(D, checks=False), "average"), t=1 - cut, criterion="distance")
    c = np.bincount(lab)[1:]
    return len(c), c.max() / n


def rarefied(S, k, rng):
    """mean clusters and largest-cluster share over random subsets of k solutions"""
    n = len(S)
    if n == k:
        return nclusters(S, CUT)
    v = [nclusters(S[np.ix_(ix, ix)], CUT) for ix in (rng.choice(n, k, replace=False) for _ in range(SUB))]
    return float(np.mean([a for a, _ in v])), float(np.mean([b for _, b in v]))


def matrix(ids, sim):
    idx = {x: i for i, x in enumerate(ids)}
    S = np.eye(len(ids))
    for (a, b), s in sim.items():
        if a in idx and b in idx:
            S[idx[a], idx[b]] = S[idx[b], idx[a]] = s
    return S


def calibrate():
    z = np.load(ALGO / "divalgo" / "pairs_measure1.npz")
    # strict contrast on problems with both same- and different-algorithm pairs, as in algorithm_discrimination
    both = {p for p in set(z["problem"][z["cls"] == 1]) & set(z["problem"][z["cls"] == 0])}
    m = (z["cls"] >= 0) & np.isin(z["problem"], list(both))
    s, y = z["sim"][m], z["cls"][m] == 1
    grid = np.round(np.arange(0.50, 0.95, 0.005), 3)
    j = [(y & (s >= t)).sum() / y.sum() + ((~y) & (s < t)).sum() / (~y).sum() - 1 for t in grid]
    cut = float(grid[int(np.argmax(j))])
    # per-problem means of same and different pairs (strict) for the scale
    per = collections.defaultdict(lambda: [[], []])
    for p, c, v in zip(z["problem"][m], z["cls"][m], z["sim"][m]):
        per[p][0 if c == 1 else 1].append(v)
    diffs = [np.mean(a) - np.mean(b) for a, b in per.values() if a and b]
    return z, cut, dict(cut=cut, youden_j=rd(max(j)), same_mean=rd(s[y].mean()), different_mean=rd(s[~y].mean()),
                        difference=rd(s[y].mean() - s[~y].mean()),
                        per_problem_difference_median=rd(np.median(diffs)), problems=len(diffs))


def validity(src, k):
    """rarefied cluster count vs number of distinct algorithm signatures in the same subsets"""
    z = np.load(ALGO / src / "pairs_measure1.npz")
    ip, sg = z["item_problem"], z["item_sig"]
    sim = collections.defaultdict(dict)
    for p, a, b, v in zip(z["problem"], z["a"], z["b"], z["sim"]):
        sim[p][(int(a), int(b))] = float(v)
    rng = np.random.default_rng(7)
    est, true = [], []
    for p in sorted(sim):
        ids = [i for i in range(len(ip)) if ip[i] == p]
        if len(ids) < k:
            continue
        S = matrix(ids, sim[p])
        e, t = [], []
        for _ in range(20):
            ix = rng.choice(len(ids), k, replace=False)
            e.append(nclusters(S[np.ix_(ix, ix)], CUT)[0])
            t.append(len({int(sg[ids[i]]) for i in ix}))
        est.append(np.mean(e))
        true.append(np.mean(t))
    r = spearmanr(est, true)
    return dict(k=k, problems=len(est), spearman=rd(r.statistic), p=rd(r.pvalue, 6),
                estimated_median=rd(np.median(est)), labelled_median=rd(np.median(true)))


def field_clusters(rel, k):
    items = {r["item"]: r for r in csv.DictReader(open(rel / "field_items.csv", encoding="utf-8"))
             if r["group"] in ("PCK2026_submission_C1", "CodeNet") and r["lang"] == "cpp"}
    sim = {}
    with gzip.open(rel / "field_pairs.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["item_a"] in items and r["item_b"] in items:
                sim[(r["item_a"], r["item_b"])] = float(r["similarity"])
    cells = collections.defaultdict(list)
    for i, r in items.items():
        cells[(r["group"], r["problem"])].append(i)
    rng = np.random.default_rng(11)
    val = {"PCK2026_submission_C1": [[], []], "CodeNet": [[], []]}
    for (g, p), ids in sorted(cells.items()):
        if len(ids) < k:
            continue
        c, share = rarefied(matrix(ids, sim), k, rng)
        val[g][0].append(c)
        val[g][1].append(share)
    return dict(k=k, clusters=two_group(val["PCK2026_submission_C1"][0], val["CodeNet"][0]),
                largest_cluster_share=two_group(val["PCK2026_submission_C1"][1], val["CodeNet"][1]))


def aoj_load(rel, which):
    sol = list(csv.DictReader(open(rel / f"aoj_{which}_solutions.csv", encoding="utf-8")))
    sim = collections.defaultdict(dict)
    with gzip.open(rel / f"aoj_{which}_pairs.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            sim[(r["problem"], r["side"])][(r["solution_a"], r["solution_b"])] = float(r["similarity"])
    return sol, sim


def aoj_clusters(sol, sim, k):
    cells = collections.defaultdict(list)
    for r in sol:
        if r["lang"] == "cpp":
            cells[(r["problem"], r["side"])].append(r["solution"])
    rng = np.random.default_rng(13)
    d, ds = [], []
    for p in sorted({p for p, _ in cells}):
        if min(len(cells[(p, "before")]), len(cells[(p, "after")])) < k:
            continue
        b = rarefied(matrix(cells[(p, "before")], sim[(p, "before")]), k, rng)
        a = rarefied(matrix(cells[(p, "after")], sim[(p, "after")]), k, rng)
        d.append(a[0] - b[0])
        ds.append(a[1] - b[1])
    return dict(k=k, problems=len(d), clusters_change_median=rd(np.median(d)), clusters_change_ci95=boot_median(d),
                clusters_change_p=signflip(d), largest_share_change_median=rd(np.median(ds)),
                largest_share_change_ci95=boot_median(ds))


# ------------------------------------------------------------------ length
def field_length(rel):
    items = {r["item"]: r for r in csv.DictReader(open(rel / "field_items.csv", encoding="utf-8"))
             if r["group"] in ("PCK2026_submission_C1", "CodeNet")}
    pairs = []
    with gzip.open(rel / "field_pairs.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["item_a"] in items and r["item_b"] in items:
                a, b = items[r["item_a"]], items[r["item_b"]]
                pairs.append((a["group"], a["problem"], float(r["similarity"]),
                              np.log1p((int(a["tokens"]) * int(b["tokens"])) ** .5),
                              int(a["windows"]) == 1 and int(b["windows"]) == 1))
    multi = {g: np.mean([int(r["windows"]) > 1 for r in items.values() if r["group"] == g])
             for g in ("PCK2026_submission_C1", "CodeNet")}

    def cellmeans(sel, w=None):
        acc = collections.defaultdict(lambda: [0.0, 0.0])
        for k, x in enumerate(pairs):
            if sel(x):
                wt = 1.0 if w is None else w[k]
                acc[(x[0], x[1])][0] += wt * x[2]
                acc[(x[0], x[1])][1] += wt
        y1 = [s / n for (g, _), (s, n) in acc.items() if g == "PCK2026_submission_C1" and n > 0]
        y0 = [s / n for (g, _), (s, n) in acc.items() if g == "CodeNet" and n > 0]
        return y1, y0
    out = dict(multi_window_share=dict(pck2026=rd(multi["PCK2026_submission_C1"]), codenet=rd(multi["CodeNet"])))
    out["all_pairs"] = two_group(*cellmeans(lambda x: True))
    out["single_window_pairs"] = two_group(*cellmeans(lambda x: x[4]))
    # CodeNet pairs reweighted to the PCK 2026 pair-length distribution (deciles of the PCK pair lengths)
    L1 = np.array([x[3] for x in pairs if x[0] == "PCK2026_submission_C1"])
    edges = np.quantile(L1, np.linspace(0, 1, 11)[1:-1])
    binof = [int(np.searchsorted(edges, x[3])) for x in pairs]
    n1 = collections.Counter(b for b, x in zip(binof, pairs) if x[0] == "PCK2026_submission_C1")
    n0 = collections.Counter(b for b, x in zip(binof, pairs) if x[0] == "CodeNet")
    w = [1.0 if x[0] != "CodeNet" else (n1[b] / sum(n1.values())) / (n0[b] / sum(n0.values())) for b, x in zip(binof, pairs)]
    out["codenet_reweighted_to_pck_length"] = two_group(*cellmeans(lambda x: True, w))
    out["codenet_pairs_per_pck_length_decile"] = [n0[b] for b in range(10)]
    return out


def answers_vs_codenet(rel):
    """M1: the AI answers in hand (model output as received in the session) against pre-AI CodeNet and against the
    same participants' accepted submissions, problem-level mean pairwise similarity (same-language pairs)"""
    items = {r["item"]: r for r in csv.DictReader(open(rel / "field_items.csv", encoding="utf-8"))
             if r["group"] in ("PCK2026_answer", "PCK2026_submission", "CodeNet")}
    acc = collections.defaultdict(list)
    with gzip.open(rel / "field_pairs.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["item_a"] in items and r["item_b"] in items:
                a = items[r["item_a"]]
                acc[(a["group"], a["problem"])].append(float(r["similarity"]))
    y = {g: [np.mean(v) for (h, _), v in sorted(acc.items()) if h == g]
         for g in ("PCK2026_answer", "PCK2026_submission", "CodeNet")}
    return dict(answers_vs_codenet=two_group(y["PCK2026_answer"], y["CodeNet"]),
                submissions_vs_codenet=two_group(y["PCK2026_submission"], y["CodeNet"]))


def window_effect(sol, sim):
    """pre-AI (before side): within-problem regression of pair similarity on log length (quadratic) and on
    one or both programs spanning several windows; problem bootstrap of the coefficients"""
    info = {(r["problem"], r["solution"]): r for r in sol if r["side"] == "before" and r["lang"] == "cpp"}
    rows = collections.defaultdict(list)
    for (p, side), d in sim.items():
        if side != "before":
            continue
        for (a, b), s in d.items():
            ra, rb = info.get((p, a)), info.get((p, b))
            if ra is None or rb is None:
                continue
            ll = np.log1p((int(ra["tokens"]) * int(rb["tokens"])) ** .5)
            ma, mb = int(ra["windows"]) > 1, int(rb["windows"]) > 1
            rows[p].append((s, ll, ll * ll, float(ma != mb), float(ma and mb)))
    probs = sorted(rows)
    dem = {}
    for p in probs:
        X = np.array(rows[p])
        dem[p] = X - X.mean(0)
    n_pairs = collections.Counter()
    for p in probs:
        X = np.array(rows[p])
        n_pairs["one"] += int(X[:, 3].sum())
        n_pairs["both"] += int(X[:, 4].sum())
        n_pairs["all"] += len(X)

    def fit(ps):
        Z = np.vstack([dem[p] for p in ps])
        return np.linalg.lstsq(Z[:, 1:], Z[:, 0], rcond=None)[0]
    b = fit(probs)
    rng = np.random.default_rng(17)
    bs = np.array([fit([probs[i] for i in rng.integers(0, len(probs), len(probs))]) for _ in range(REPS)])
    return dict(problems=len(probs), pairs=dict(n_pairs),
                one_multi_window=rd(b[2]), one_multi_window_ci95=[rd(np.quantile(bs[:, 2], .025)), rd(np.quantile(bs[:, 2], .975))],
                both_multi_window=rd(b[3]), both_multi_window_ci95=[rd(np.quantile(bs[:, 3], .025)), rd(np.quantile(bs[:, 3], .975))])


def main():
    global CUT
    rel = Path(sys.argv[1])
    z, CUT, cal = calibrate()
    field = json.loads((RES / "revision" / "measure.json").read_text(encoding="utf-8"))["field_truncation_sensitivity"]
    gap = field["full_windows"]["gap"]
    ucl = {w: json.loads((RES / "aoj_same_problem" / w / "summary.json").read_text(encoding="utf-8"))["primary"]["ci95"][1]
           for w in ("challenge", "course")}
    res = dict(scale=dict(**cal, field_gap=gap, field_gap_in_algorithm_units=rd(gap / cal["difference"], 3),
                          aoj_upper_limits=ucl,
                          aoj_upper_limits_in_algorithm_units={w: rd(u / cal["difference"], 3) for w, u in ucl.items()}))
    res["cluster_validity"] = dict(divalgo=validity("divalgo", 7), codenet_sample=validity("codenet", 7))
    print(json.dumps(res, indent=1), flush=True)
    res["field_clusters"] = field_clusters(rel, 7)
    print(json.dumps(res["field_clusters"], indent=1), flush=True)
    res["field_length"] = field_length(rel)
    print(json.dumps(res["field_length"], indent=1), flush=True)
    res["answers"] = answers_vs_codenet(rel)
    print(json.dumps(res["answers"], indent=1), flush=True)
    res["aoj"] = {}
    for w in ("challenge", "course"):
        sol, sim = aoj_load(rel, w)
        res["aoj"][w] = dict(clusters=aoj_clusters(sol, sim, 10), window_effect_before=window_effect(sol, sim))
        print(w, json.dumps(res["aoj"][w], indent=1), flush=True)
    res["note"] = ("Measure #1 (fine-tuned, template-stripped). Clusters: average linkage, merged while the average "
                   "similarity is at least the cut that maximises Youden's J for same vs different algorithms (strict) "
                   "on DivAlgo; counts are means over random subsets of k solutions (C++ only). Field gaps: median "
                   "over problems, PCK 2026 minus pre-AI CodeNet, within-group problem bootstrap and permutation p. "
                   "AOJ: per-problem change after minus before, problem bootstrap and sign-flip p. Window effect: "
                   "before side only, problem fixed effects, quadratic in log pair length.")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
