"""placebo cuts and measure validation, on pre-AI CodeNet AOJ code only (2009-2020).

(1) Placebo cuts. For a fake cut year Y in (2014, 2016, 2018), first accepted C++ solutions to the
    same problem in [Y-3, Y) ("early") and [Y, Y+3) ("late"); 21 solvers drawn per side, up to 150
    problems per cut with >= 21 solvers on both sides (seed 2026). Per problem: late - early of the
    mean pairwise similarity. With no AI in either window, this is the drift a real before/after-
    ChatGPT comparison has to exceed.
(2) Validation. A pool of C++ first accepted solutions from users who solved many of the same
    popular problems. A measure is valid for if it tracks the problem (different users, same
    problem: high) more than the person (same user, different problems: low). Reported:
    MAP@R retrieval of same-problem solutions, mean similarity by pair type, and the AUC of
    "same problem, other user" over "same user, other problem" pairs.

Measures: token TF-IDF (1-3-grams of the anonymised token stream), UniXcoder (raw, anon),
Qwen2.5-Coder-1.5B last layer (anon); each uncentred and centred (placebo: each window on its own
mean; validation: pool mean). GPU, idle priority, one CPU thread. Aggregates only ->
results/placebo_validation/.

  python -I code/placebo_validation.py
"""
from __future__ import annotations

import collections
import csv
import json
import os
import random
import sqlite3
import statistics as st
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_pilot as P  # noqa: E402  (idle priority, 1 thread, GPU cap, offline)
import second_model as Q  # noqa: E402
import style_check as S  # noqa: E402

import torch  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from convergence_feasibility import CN_PCK  # noqa: E402

OUT = P.ROOT / "results" / "placebo_validation"
CUTS = (2014, 2016, 2018)
GROUP, MAX_PROBS = 21, 150
VAL_PROBS, VAL_MIN_SOLVED, VAL_USERS = 100, 10, 300
CACHE = Path(os.environ["SC_EMB_CACHE"]) if os.environ.get("SC_EMB_CACHE") else None


def year(ts):
    return datetime.fromtimestamp(int(ts), timezone.utc).year


def first_cpp():
    first = {}
    for m in sorted(csv.DictReader(open(CN_PCK / "full.csv", encoding="utf-8")), key=lambda m: int(m["date"])):
        k = (m["user_id"], m["problem_id"])
        if m["status"] == "Accepted" and m["language"] == "C++" and k not in first:
            first[k] = m
    return first


def build_units(first):
    rng = random.Random(P.SEED)
    placebo = {}  # (cut, problem, side) -> [submission_id]
    for cut in CUTS:
        sides = collections.defaultdict(lambda: ([], []))
        for (u, p), m in first.items():
            y = year(m["date"])
            if cut - 3 <= y < cut:
                sides[p][0].append(m["submission_id"])
            elif cut <= y < cut + 3:
                sides[p][1].append(m["submission_id"])
        ok = sorted(p for p, (a, b) in sides.items() if len(a) >= GROUP and len(b) >= GROUP)
        for p in rng.sample(ok, min(MAX_PROBS, len(ok))):
            for s, lst in zip(("early", "late"), sides[p]):
                placebo[(cut, p, s)] = rng.sample(sorted(lst), GROUP)
    # validation pool: popular problems, users who solved many of them
    by_p = collections.Counter(p for _, p in first)
    top = {p for p, _ in by_p.most_common(VAL_PROBS)}
    per_u = collections.defaultdict(list)
    for (u, p), m in first.items():
        if p in top:
            per_u[u].append(m["submission_id"])
    users = sorted(u for u, l in per_u.items() if len(l) >= VAL_MIN_SOLVED)
    users = rng.sample(users, min(VAL_USERS, len(users)))
    val = [(u, sid) for u in users for sid in sorted(per_u[u])]
    meta = {m["submission_id"]: (u, p) for (u, p), m in first.items()}
    return placebo, val, meta


def fetch_code(sids):
    db = sqlite3.connect(CN_PCK / "aoj_code.sqlite")
    out = {}
    for s in sids:
        r = db.execute("select code from code where submission_id=?", (s,)).fetchone()
        if r:
            out[s] = r[0]
    return out


def embed_all(code, wl):
    sids = sorted(code)
    raw = [code[s] for s in sids]
    anon = [S.make_anon(wl)(c) for c in raw]
    if CACHE and CACHE.exists():
        embs = torch.load(CACHE)
        if embs.get("_sids") == sids:
            return sids, anon, embs
    embs = {"_sids": sids}
    with torch.no_grad():
        embs["unixcoder_raw"] = P.unixcoder(raw)
        embs["unixcoder_anon"] = P.unixcoder(anon)
        q = Q.qwen_embed({"anon": anon})
        embs["qwen_last_anon"] = q[("anon", "qwen_last")]
    if CACHE:
        torch.save(embs, CACHE)
    return sids, anon, embs


def tfidf(anon):
    tv = TfidfVectorizer(ngram_range=(1, 3), token_pattern=r"[A-Za-z_]\w*|\d+|\S", sublinear_tf=True,
                         lowercase=False, min_df=2, dtype="float32")
    return tv.fit_transform(anon)


def norm(E):
    return torch.nn.functional.normalize(E.float(), dim=1)


def centred(E, idx_groups):
    E = E.float().clone()
    for idx in idx_groups:
        E[idx] = E[idx] - E[idx].mean(0, keepdim=True)
    return norm(E)


def mean_pair(E, idx):
    G = E[idx] @ E[idx].T
    n = len(idx)
    return float((G.sum() - G.diagonal().sum()) / (n * (n - 1)))


def boot_ci(x, reps=5000, seed=1):
    rng = random.Random(seed)
    m = [st.median(rng.choices(x, k=len(x))) for _ in range(reps)]
    m.sort()
    return [round(m[int(0.025 * reps)], 4), round(m[int(0.975 * reps)], 4)]


def placebo_stats(views, row, placebo):
    res, per = {}, []
    for name, E0 in views.items():
        for centre in ("none", "own"):
            out = {}
            for cut in CUTS:
                keys = [k for k in placebo if k[0] == cut]
                groups = {k: [row[s] for s in placebo[k] if s in row] for k in keys}
                if centre == "own":
                    side_idx = [sum((g for k, g in groups.items() if k[2] == s), []) for s in ("early", "late")]
                    E = centred(E0, side_idx)
                else:
                    E = norm(E0)
                diffs = []
                for p in sorted({k[1] for k in keys}):
                    a, b = groups.get((cut, p, "early"), []), groups.get((cut, p, "late"), [])
                    if len(a) >= 10 and len(b) >= 10:
                        ea, eb = mean_pair(E, a), mean_pair(E, b)
                        va, vb = P.vendi(E[a]) / len(a), P.vendi(E[b]) / len(b)
                        diffs.append((eb - ea, vb - va))
                        per.append(dict(measure=name, centred=centre, cut=cut, problem=p, early=round(ea, 4),
                                        late=round(eb, 4), vendi_early=round(va, 4), vendi_late=round(vb, 4)))
                d = [x for x, _ in diffs]
                v = [y for _, y in diffs]
                out[str(cut)] = dict(problems=len(d), median_late_minus_early=round(st.median(d), 4),
                                     ci95=boot_ci(d), share_positive=round(sum(x > 0 for x in d) / len(d), 4),
                                     abs_p95=round(sorted(abs(x) for x in d)[int(0.95 * len(d)) - 1], 4),
                                     vendi_median_late_minus_early=round(st.median(v), 4))
            res[f"{name}|{centre}"] = out
            P.log("placebo", name, centre, json.dumps(out))
    return res, per


def map_at_r(E, labels):
    G = E @ E.T
    G.fill_diagonal_(-2)
    lab = torch.tensor(labels)
    aps = []
    order = G.argsort(dim=1, descending=True)
    for i in range(len(labels)):
        R = int((lab == lab[i]).sum()) - 1
        if R < 1:
            continue
        hit = (lab[order[i, :R]] == lab[i]).float()
        aps.append(float((hit * hit.cumsum(0) / torch.arange(1, R + 1)).sum() / R))
    return st.mean(aps)


def validation_stats(views, row, val, meta):
    idx = [row[s] for _, s in val if s in row]
    users = [meta[s][0] for _, s in val if s in row]
    probs = [meta[s][1] for _, s in val if s in row]
    pid = {p: i for i, p in enumerate(sorted(set(probs)))}
    uid = {u: i for i, u in enumerate(sorted(set(users)))}
    res = {}
    for name, E0 in views.items():
        for centre in ("none", "own"):
            E = norm(E0[idx]) if centre == "none" else centred(E0[idx], [list(range(len(idx)))])
            G = E @ E.T
            U = torch.tensor([uid[u] for u in users])
            Pm = torch.tensor([pid[p] for p in probs])
            same_u, same_p = U[:, None] == U[None, :], Pm[:, None] == Pm[None, :]
            upper = torch.ones(len(idx), len(idx), dtype=torch.bool).triu(1)
            sp = G[same_p & ~same_u & upper]
            su = G[same_u & ~same_p & upper]
            nn = G[~same_u & ~same_p & upper]
            sub = torch.randperm(len(nn), generator=torch.Generator().manual_seed(P.SEED))[:200000]
            nn = nn[sub]
            sp, su = sp.tolist(), su.tolist()
            nn = nn.tolist()
            auc = roc_auc_score([1] * len(sp) + [0] * len(su), sp + su)
            res[f"{name}|{centre}"] = dict(
                map_at_r=round(map_at_r(E, [pid[p] for p in probs]), 4),
                same_problem_other_user=round(st.mean(sp), 4), same_user_other_problem=round(st.mean(su), 4),
                other_user_other_problem=round(st.mean(nn), 4),
                auc_problem_over_person=round(auc, 4), pairs=dict(sp=len(sp), su=len(su), nn=len(nn)))
            P.log("validation", name, centre, json.dumps(res[f"{name}|{centre}"]))
    return res, dict(solutions=len(idx), users=len(set(users)), problems=len(set(probs)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    first = first_cpp()
    placebo, val, meta = build_units(first)
    sids = {s for l in placebo.values() for s in l} | {s for _, s in val}
    P.log("unique solutions", len(sids), "placebo groups", len(placebo), "validation", len(val))
    code = fetch_code(sorted(sids))
    wl = S.whitelists([("CodeNet", None, "C++", c) for c in code.values()])["C++"]
    order, anon, embs = embed_all(code, wl)
    row = {s: i for i, s in enumerate(order)}
    X = tfidf(anon)
    views = {k: v for k, v in embs.items() if k != "_sids"}
    import scipy.sparse as sp_
    # TF-IDF is too wide for dense pairwise work: reduce to 256 dims with truncated SVD
    from sklearn.decomposition import TruncatedSVD
    views["tfidf_anon_svd256"] = torch.tensor(TruncatedSVD(256, random_state=P.SEED).fit_transform(
        sp_.csr_matrix(X)), dtype=torch.float32)
    pres, per = placebo_stats(views, row, placebo)
    vres, vinfo = validation_stats(views, row, val, meta)
    with open(OUT / "placebo_per_problem.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per[0]))
        w.writeheader()
        w.writerows(per)
    (OUT / "summary.json").write_text(json.dumps(dict(
        placebo=pres, validation=vres, validation_pool=vinfo,
        placebo_design=dict(cuts=CUTS, window_years=3, solvers_per_side=GROUP, max_problems_per_cut=MAX_PROBS,
                            language="C++", unit="first accepted solution per user and problem"),
        note=("Pre-AI CodeNet AOJ only. Placebo: per-problem late minus early mean pairwise cosine (median over "
              "problems, bootstrap 95% CI). Validation: MAP@R of same-problem retrieval; mean cosine by pair type; "
              "AUC of same-problem/other-user over same-user/other-problem pairs. TF-IDF reduced by truncated SVD "
              "(256). Aggregates only.")), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
