"""Author-aware uncertainty for the AOJ before/after comparison (TOSEM v11; review: "the same solvers appear
across problems, so problem-level deltas are not independent").

Inputs: the release tables (measure #1 pair similarities) and a local map from release solution codes to hashed
AOJ user ids (rebuilt by replaying the release export's random codes; never committed). Statistic as in the
paper: per problem, mean same-language pair similarity after the cut minus before; median over problems.
Uncertainty: (a) problem bootstrap (as reported); (b) two-way pigeonhole bootstrap (Owen 2007): problems and
users are resampled independently with replacement; a pair's weight is the product of its two users'
multiplicities, a problem's weight its multiplicity; sides without weight drop the problem from that replicate.
Also solver concentration (solutions per user, problems per user). Aggregates only ->
results/author_bootstrap/summary.json

  python -I code/author_bootstrap.py work/release_data work/author_boot/users.json
"""
import collections
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results" / "author_bootstrap"
B = 2000


def wmedian(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, c[-1] / 2)])


def run(data, users, which, rng):
    pairs = collections.defaultdict(list)  # (problem, side) -> [(ua, ub, sim)]
    with gzip.open(data / f"aoj_{which}_pairs.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            p = r["problem"]
            pairs[(p, r["side"])].append((users[f"{p}|{r['solution_a']}"][0], users[f"{p}|{r['solution_b']}"][0],
                                          float(r["similarity"])))
    probs = sorted({p for p, _ in pairs if (p, "before") in pairs and (p, "after") in pairs})
    uid = {u: k for k, u in enumerate(sorted({u for v in pairs.values() for a, b, _ in v for u in (a, b)}))}
    arr = {k: (np.array([uid[a] for a, _, _ in v]), np.array([uid[b] for _, b, _ in v]), np.array([s for *_, s in v]))
           for k, v in pairs.items()}
    delta = np.array([arr[(p, "after")][2].mean() - arr[(p, "before")][2].mean() for p in probs])
    obs = float(np.median(delta))
    pb, tw = [], []
    for _ in range(B):
        pb.append(float(np.median(delta[rng.integers(0, len(probs), len(probs))])))
        cu = rng.poisson(1.0, len(uid)).astype(float)  # users: Poisson(1) multiplicities (pigeonhole approximation)
        cp = rng.multinomial(len(probs), np.full(len(probs), 1 / len(probs))).astype(float)
        d, w = [], []
        for k, p in enumerate(probs):
            if cp[k] == 0:
                continue
            m = []
            for side in ("before", "after"):
                a, b, s = arr[(p, side)]
                ww = cu[a] * cu[b]
                m.append((ww @ s) / ww.sum() if ww.sum() > 0 else None)
            if None not in m:
                d.append(m[1] - m[0])
                w.append(cp[k])
        tw.append(wmedian(np.array(d), np.array(w)))
    sols = collections.Counter()
    probs_of = collections.defaultdict(set)
    for key, (u, side, _) in ((k, v) for k, v in users.items()):
        p = key.split("|")[0]
        if p in set(probs):
            sols[u] += 1
            probs_of[u].add(p)
    n = sum(sols.values())
    top = sorted(sols.values(), reverse=True)
    ci = lambda v: [round(float(np.quantile(v, .025)), 4), round(float(np.quantile(v, .975)), 4)]  # noqa: E731
    return dict(problems=len(probs), median_delta=round(obs, 4), problem_bootstrap_ci95=ci(pb),
                two_way_user_problem_bootstrap_ci95=ci(tw),
                two_way_share_above_zero=round(float(np.mean(np.array(tw) > 0)), 3),
                solvers=dict(users=len(sols), solutions=n, median_problems_per_user=float(np.median([len(v) for v in probs_of.values()])),
                             max_problems_per_user=max(len(v) for v in probs_of.values()),
                             share_solutions_top_1pct_users=round(sum(top[:max(1, len(top) // 100)]) / n, 3),
                             share_users_single_problem=round(sum(len(v) == 1 for v in probs_of.values()) / len(probs_of), 3)))


def main():
    data, users = Path(sys.argv[1]), json.load(open(sys.argv[2], encoding="utf-8"))
    rng = np.random.default_rng(7)
    out = {w: run(data, users[w], w, rng) for w in ("challenge", "course")}
    for w in ("challenge", "course"):  # experience of the analysed C/C++ solvers (prior first accepted solutions)
        sol = list(csv.DictReader(open(data / f"aoj_{w}_solutions.csv", encoding="utf-8")))
        out[w]["prior_solved_median"] = {s: float(np.median([int(r["prior_solved"]) for r in sol if r["side"] == s]))
                                         for s in ("before", "after")}
    out["note"] = (f"{B} replicates. Two-way bootstrap: problems resampled with replacement, users with Poisson(1) "
                   "multiplicities, pair weight = product of its users' multiplicities. Measure #1, release tables.")
    print(json.dumps(out, indent=1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
