"""same-problem before/after analysis, implementing the pre-specified analysis plan.

  python -I code/aoj_analysis.py aoj challenge     # C2 (main), public AOJ code
  python -I code/aoj_analysis.py aoj course        # C3 (extension), separate
  python -I code/aoj_analysis.py test              # pipeline test on pre-AI CodeNet
                                                                              # (fake cut 2018; NOT a result)
Plan sections: §3 exclusions and equal n; §4 primary measure (#1); §5 sign-flip test, bootstrap CI;
§6.1 population shift (experience reweighting, returning solvers, pair-level mixed model); §6.2 length;
§6.3 duplicates; §6.4 threshold >= 50; §6.5 year since cut; §6.6 Vendi; §6.7 specification curve over the
15 measures x sets x thresholds x adjustments; §6.8 heterogeneity; §7 PCK 2026 position (descriptive).
Holm correction within each family. Code, embeddings and per-solution tables stay in SC_WORK (local work directory);
aggregates only -> results/aoj_same_problem/ (test run: .../aoj_same_problem_test/).
"""
from __future__ import annotations

import bisect
import collections
import csv
import json
import math
import os
import random
import sqlite3
import statistics as st
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finetune as F  # noqa: E402  (views, embed, models; idle priority, GPU cap)
import style_check as S  # noqa: E402

import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("SC_WORK", "work/aoj_analysis"))
FT_WORK = Path(os.environ["SC_FT_WORK"])
AOJ_CACHE = Path(os.environ.get("SC_AOJ_CACHE", "work/aoj_cache"))
CAP, MIN_N, MIN_TOK, SEED = 25, 15, 20, 2026
CUT_MS = datetime(2022, 11, 30, tzinfo=timezone.utc).timestamp() * 1000
VALID_AUC = 0.7


# ================================================================ loaders
def problem_meta():
    src = {r["problem"]: r for r in csv.DictReader(open(
        ROOT / "results/aoj_public_all/challenge_sources.csv", encoding="utf-8"))}
    cnt = {r["problem"]: r for r in csv.DictReader(open(
        ROOT / "results/aoj_public_all/per_problem.csv", encoding="utf-8"))}
    plist = AOJ_CACHE / "all" / "_problems.json"
    rate = {p["id"]: p.get("successRate") for p in json.loads(plist.read_text(encoding="utf-8"))} if plist.exists() else {}
    meta = {}
    for p, r in cnt.items():
        meta[p] = dict(kind=src.get(p, {}).get("kind", "course" if not p.isdigit() else "unknown"),
                       time_limit=src.get(p, {}).get("time_limit"), success_rate=rate.get(p),
                       ge50=int(r["before_public_users_cpp"]) >= 50 and int(r["after_public_users_cpp"]) >= 50)
    return meta


def load_aoj(which):
    """units: dict uid -> {problem, side, date_ms, lang, code, user}; experience(uid); returning(uid)"""
    code_dir = AOJ_CACHE / "code"
    man = [json.loads(l) for l in (code_dir / f"manifest_{which}.jsonl").open(encoding="utf-8")]
    jid_user = {}
    for f in (AOJ_CACHE / "lists").glob("*.json"):
        for jid, date, pol, lang, user in json.loads(f.read_text(encoding="utf-8")):
            jid_user[jid] = user
    dates = collections.defaultdict(list)  # user -> first accepted dates over all queried problems
    for f in (AOJ_CACHE / "all").glob("*.json"):
        if f.name.startswith("_"):
            continue
        first = {}
        for d, pol, lang, user in json.loads(f.read_text(encoding="utf-8")):
            first[user] = min(first.get(user, d), d)
        for u, d in first.items():
            dates[u].append(d)
    for u in dates:
        dates[u].sort()
    units = {}
    for m in man:
        if m["side"] == "before" and m["date"] >= CUT_MS:
            continue
        user = jid_user.get(m["judgeId"], m["user"])
        lang = "c" if m["language"].upper().startswith("C") and not m["language"].upper().startswith("C++") else "cpp"
        units[m["judgeId"]] = dict(problem=m["problem"], side=m["side"], date_ms=m["date"], lang=lang,
                                   code=(code_dir / m["path"]).read_text(encoding="utf-8", errors="ignore"), user=user,
                                   experience=bisect.bisect_left(dates.get(user, []), m["date"]),
                                   returning=bool(dates.get(user)) and dates[user][0] < CUT_MS)
    return units


def load_test():
    """pre-AI CodeNet: fake cut 2018 on the same challenge problems (pipeline test only)"""
    import codenet_checks as C
    db = sqlite3.connect(C.DB)
    probs = C.usable()
    in_cn = [p for p in probs if db.execute("select 1 from code where problem_id=? limit 1", ("p" + p.zfill(5),)).fetchone()]
    C.CUTS = (2018,)
    C.CAP = CAP
    pl = C.placebo_units(db, in_cn)
    cut = datetime(2018, 1, 1, tzinfo=timezone.utc).timestamp()
    first_dates = collections.defaultdict(list)
    for user, d in db.execute("select user_id, min(date) from code group by user_id, problem_id"):
        first_dates[user].append(d)
    for u in first_dates:
        first_dates[u].sort()
    units = {}
    for (c, p, side), sids in pl.items():
        for s in sids:
            code, lang, user, d = db.execute("select code, language, user_id, date from code where submission_id=?", (s,)).fetchone()
            units[s] = dict(problem=p, side="before" if side == "early" else "after", date_ms=d * 1000,
                            lang="c" if lang == "C" else "cpp", code=code, user=user,
                            experience=bisect.bisect_left(first_dates[user], d), returning=first_dates[user][0] < cut)
    return units


# ================================================================ preparation (§3)
def prepare(units, tag):
    w = WORK / tag
    (w / "in").mkdir(parents=True, exist_ok=True)
    uids = sorted(units, key=str)
    man = []
    for i, u in enumerate(uids):
        x = units[u]
        f = w / "in" / f"{i}.{x['lang']}"
        f.write_text(F.NONASCII.sub("?", S.nocomment(x["code"])), encoding="utf-8")
        man.append(dict(id=i, uid=str(u), lang=x["lang"], path=str(f).replace("\\", "/"), source="AOJ",
                        group=f"{x['problem']}|{x['side']}"))
    (w / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    if os.environ.get("SC_SKIP_NODE") == "1":  # parsing done earlier on another machine (same inputs)
        assert (w / "pruned" / "prune.jsonl").exists() and (w / "out" / "dolos.csv").exists()
        return w, man
    flags = 0x40 if sys.platform == "win32" else 0
    subprocess.run(["node", str(Path(__file__).with_name("prune.mjs")), str(w / "manifest.json"), str(w / "pruned")],
                   check=True, creationflags=flags)
    subprocess.run(["node", str(Path(__file__).with_name("ast_dolos.mjs")), str(w / "manifest.json"), str(w / "out")],
                   check=True, creationflags=flags)
    return w, man


def exclusions(units, man, w, an):
    prune = {}
    with open(w / "pruned" / "prune.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            prune[r["id"]] = r
    counts = collections.Counter()
    keep = collections.defaultdict(list)
    for m in man:
        x = units[m["uid"]]
        if not prune[m["id"]]["ok"]:
            counts[f"{x['side']}_no_main"] += 1
            continue
        if len(an[m["id"]].split()) < MIN_TOK:
            counts[f"{x['side']}_too_short"] += 1
            continue
        keep[(x["problem"], x["side"])].append(m["id"])
    rng = random.Random(SEED)
    groups = {}
    for p in sorted({k[0] for k in keep}):
        b, a = sorted(keep.get((p, "before"), [])), sorted(keep.get((p, "after"), []))
        n = min(len(b), len(a), CAP)
        if n < MIN_N:
            counts["problems_dropped_n_lt_15"] += 1
            continue
        groups[p] = dict(before=rng.sample(b, n), after=rng.sample(a, n))
    return groups, dict(counts)


def views(man, w):
    """anonymised and stripped views; identifier whitelist from pre-AI CodeNet only (training items and the
    CodeNet items of the field comparison), never from AOJ code"""
    ft = json.loads((FT_WORK / "manifest.json").read_text(encoding="utf-8"))
    cn = [m for m in ft if m["study"] == "TRAIN" or (m["study"] == "C1" and m["source"] != "PCK2026_AI")]
    L = {"c": "C", "cpp": "C++", "java": "Java"}
    wl = S.whitelists([("CodeNet", None, L[m["lang"]], Path(m["path"]).read_text(encoding="utf-8")) for m in cn])
    an, ap = {}, {}
    for m in man:
        raw = Path(m["path"]).read_text(encoding="utf-8")
        pr = (w / "pruned" / f"{m['id']}.{m['lang']}").read_text(encoding="utf-8")
        an[m["id"]] = S.make_anon(wl[L[m["lang"]]])(raw)
        ap[m["id"]] = S.make_anon(wl[L[m["lang"]]])(pr)
    return an, ap


# ================================================================ measures (15)
def measures(man, w, an, ap, valid):
    """returns name -> (E or None, pair function, validated)"""
    ids = [m["id"] for m in man]
    out = {}
    tok_t = AutoTokenizer.from_pretrained(FT_WORK / "tuned")
    models = {"tuned": (tok_t, AutoModel.from_pretrained(FT_WORK / "tuned")), "base": F.load_base()}
    embs = {}
    for mo in ("tuned", "base"):
        for vn, texts in (("anon_stripped", ap), ("anon", an)):
            embs[(mo, vn)] = F.embed(models[mo][1], models[mo][0], [texts[i] for i in ids])
        models[mo][1].cpu()
        torch.cuda.empty_cache()
    num = {("tuned", "anon_stripped", "none"): 1, ("tuned", "anon_stripped", "own"): 2, ("tuned", "anon", "none"): 3,
           ("tuned", "anon", "own"): 4, ("base", "anon_stripped", "none"): 5, ("base", "anon_stripped", "own"): 6,
           ("base", "anon", "none"): 7, ("base", "anon", "own"): 8}
    for (mo, vn, ce), k in num.items():
        out[k] = dict(name=f"UniXcoder {mo} | {vn} | {ce}", E=embs[(mo, vn)], centre=ce,
                      auc=valid["emb"][f"{mo}|{vn}|{ce}"])
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    for (vn, texts), ks in zip((("anon", an), ("anon_stripped", ap)), ((9, 10), (14, 15))):
        E = torch.zeros(len(ids), 0)
        blocks = []
        for lang in sorted({m["lang"] for m in man}):
            idx = [k for k, m in enumerate(man) if m["lang"] == lang]
            tv = TfidfVectorizer(ngram_range=(1, 3), token_pattern=r"[A-Za-z_]\w*|\d+|\S", sublinear_tf=True,
                                 lowercase=False, min_df=2, dtype="float32")
            X = tv.fit_transform(texts[ids[k]] for k in idx)
            kk = max(2, min(256, X.shape[0] - 1, X.shape[1] - 1))
            blocks.append((idx, TruncatedSVD(kk, random_state=SEED).fit_transform(X)))
        D = sum(Z.shape[1] for _, Z in blocks)
        E = torch.zeros(len(ids), D)
        off = 0
        for idx, Z in blocks:
            E[idx, off:off + Z.shape[1]] = torch.tensor(Z, dtype=torch.float32)
            off += Z.shape[1]
        for k, ce in zip(ks, ("none", "own")):
            out[k] = dict(name=f"token TF-IDF | {vn} | {ce}", E=E, centre=ce, auc=valid["tfidf"][f"token_tfidf|{vn}|{ce}"])
    import ast_dolos as A
    A.WORK = w
    _, pm = A.load_measures(man)
    for k, key in zip((11, 12, 13), ("ast_tfidf", "ast_shapes", "dolos")):
        out[k] = dict(name=key, E=None, pm=pm, key=key, centre="none", auc=valid["ast"][key])
    for k in out:
        out[k]["validated"] = out[k]["auc"] >= VALID_AUC
    return out


def centre_own(E, man, groups):
    E = E.float().clone()
    cells = collections.defaultdict(list)
    for p, g in groups.items():
        for side in ("before", "after"):
            for i in g[side]:
                cells[(side, man[i]["lang"])].append(i)
    for idx in cells.values():
        E[idx] = E[idx] - E[idx].mean(0, keepdim=True)
    return torch.nn.functional.normalize(E, dim=1)


def pair_sims(meas, man, groups):
    """(problem, side) -> list of (i, j, sim) over same-language pairs"""
    if meas["E"] is not None:
        E = centre_own(meas["E"], man, groups) if meas["centre"] == "own" else torch.nn.functional.normalize(meas["E"].float(), dim=1)
    out = {}
    for p, g in groups.items():
        for side in ("before", "after"):
            idx = g[side]
            if meas["E"] is not None:
                G = (E[idx] @ E[idx].T).numpy()
            else:
                G = meas["pm"]([man[i]["id"] for i in idx])[meas["key"]]
            out[(p, side)] = [(idx[a], idx[b], float(G[a, b])) for a in range(len(idx)) for b in range(a + 1, len(idx))
                              if man[idx[a]]["lang"] == man[idx[b]]["lang"] and not math.isnan(G[a, b])]
    return out


# ================================================================ statistics (§5)
def signflip(d, reps=20000, seed=1):
    rng = random.Random(seed)
    obs = abs(st.median(d))
    return (1 + sum(abs(st.median([x if rng.random() < .5 else -x for x in d])) >= obs for _ in range(reps))) / (1 + reps)


def boot(d, reps=5000, seed=1):
    rng = random.Random(seed)
    m = sorted(st.median(rng.choices(d, k=len(d))) for _ in range(reps))
    return [round(m[int(.025 * reps)], 4), round(m[int(.975 * reps)], 4)]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def summarise(deltas):
    d = [x for x in deltas.values() if x is not None]
    if len(d) < 5:
        return dict(problems=len(d))
    return dict(problems=len(d), median_delta=round(st.median(d), 4), ci95=boot(d), p=round(signflip(d), 5),
                share_positive=round(sum(x > 0 for x in d) / len(d), 4))


def side_mean(pairs, weight=None):
    if not pairs:
        return None
    if weight is None:
        return st.mean(s for _, _, s in pairs)
    w = [weight(i) * weight(j) for i, j, _ in pairs]
    return sum(wi * s for wi, (_, _, s) in zip(w, pairs)) / sum(w) if sum(w) > 0 else None


# ================================================================ main analysis
def analyse(units, tag, which, out_dir):
    units = {str(k): v for k, v in units.items()}
    w, man = prepare(units, tag)
    an, ap = views(man, w)
    U = {m["id"]: units[m["uid"]] for m in man}
    groups, excl = exclusions(units, man, w, an)
    meta = problem_meta()
    valid = dict(
        emb={k: v["auc_problem_over_person"] for k, v in json.loads(
            (F.OUT / "centred_validation.json").read_text(encoding="utf-8"))["results"].items()},
        tfidf={k: v["auc_problem_over_person"] for k, v in json.loads(
            (F.OUT / "tfidf_validation.json").read_text(encoding="utf-8"))["results"].items()},
        ast={k: v["auc_problem_over_person"] for k, v in json.loads(
            (ROOT / "results/ast_dolos/summary.json").read_text(encoding="utf-8"))["validation"].items()})
    M = measures(man, w, an, ap, valid)
    sets = {"all": lambda p: True}
    if which == "challenge":
        sets.update({"PCK": lambda p: meta.get(p, {}).get("kind") == "PCK",
                     "PCK+JOI": lambda p: meta.get(p, {}).get("kind") in ("PCK", "JOI")})
    thresholds = {">=21": lambda p: True, ">=50": lambda p: meta.get(p, {}).get("ge50", False)}
    # experience weights (§6.1a): after side reweighted to the before side's experience quintiles
    before_exp = sorted(U[i]["experience"] for g in groups.values() for i in g["before"])
    qs = [before_exp[int(len(before_exp) * q / 5)] for q in range(1, 5)] if before_exp else []
    binof = lambda e: bisect.bisect_right(qs, e)  # noqa: E731
    bshare = collections.Counter(binof(U[i]["experience"]) for g in groups.values() for i in g["before"])
    ashare = collections.Counter(binof(U[i]["experience"]) for g in groups.values() for i in g["after"])
    nb, na = sum(bshare.values()), sum(ashare.values())
    wexp = {b: (bshare[b] / nb) / (ashare[b] / na) if ashare[b] else 0.0 for b in range(5)}
    toks = {m["id"]: len(an[m["id"]].split()) for m in man}
    dup_key = {m["id"]: hash(an[m["id"]]) for m in man}
    runs, curve = {}, []
    for k, meas in sorted(M.items()):
        ps = pair_sims(meas, man, groups)
        adjust = {"none": None}
        if meas["validated"]:
            adjust.update({"experience_reweighted": "exp", "returning_solvers": "ret", "length": "len", "duplicates_removed": "dup"})
        for adj_name, adj in adjust.items():
            deltas_all = {}
            loglen = {}
            for p in groups:
                b, a = ps[(p, "before")], ps[(p, "after")]
                if adj == "exp":
                    sb, sa = side_mean(b), side_mean(a, lambda i: wexp[binof(U[i]["experience"])])
                elif adj == "ret":
                    ret = {i for i in groups[p]["after"] if U[i]["returning"]}
                    a2 = [t for t in a if t[0] in ret and t[1] in ret]
                    sb, sa = side_mean(b), (side_mean(a2) if len(ret) >= 10 else None)
                elif adj == "dup":
                    def dedup(pairs, idx):
                        seen, keep = set(), set()
                        for i in idx:
                            if dup_key[i] not in seen:
                                seen.add(dup_key[i])
                                keep.add(i)
                        return [t for t in pairs if t[0] in keep and t[1] in keep]
                    sb, sa = side_mean(dedup(b, groups[p]["before"])), side_mean(dedup(a, groups[p]["after"]))
                else:
                    sb, sa = side_mean(b), side_mean(a)
                deltas_all[p] = (sa - sb) if sa is not None and sb is not None else None
                loglen[p] = (math.log(st.median(toks[i] for i in groups[p]["after"]) + 1)
                             - math.log(st.median(toks[i] for i in groups[p]["before"]) + 1))
            for sname, sf in sets.items():
                for tname, tf in thresholds.items():
                    d = {p: v for p, v in deltas_all.items() if sf(p) and tf(p)}
                    if adj == "len":
                        dd = [(v, loglen[p]) for p, v in d.items() if v is not None]
                        if len(dd) >= 5:
                            y = np.array([v for v, _ in dd])
                            X = np.column_stack([np.ones(len(dd)), [l for _, l in dd]])
                            beta = np.linalg.lstsq(X, y, rcond=None)[0]
                            res_ = y - X @ beta + beta[0]  # effect at zero length change
                            r = summarise({i: float(v) for i, v in enumerate(res_)})
                            r["intercept"] = round(float(beta[0]), 4)
                        else:
                            r = dict(problems=len(dd))
                    else:
                        r = summarise(d)
                    runs[(k, sname, tname, adj_name)] = r
                    curve.append(dict(measure=k, name=meas["name"], validated=meas["validated"], auc=meas["auc"],
                                      set=sname, threshold=tname, adjustment=adj_name, **{x: r.get(x) for x in
                                      ("problems", "median_delta", "p", "share_positive")}, ci_low=(r.get("ci95") or [None, None])[0],
                                      ci_high=(r.get("ci95") or [None, None])[1]))
        if k == 1:
            primary_pairs = ps
    # §6.1c mixed model on the primary measure
    mixed = mixed_model(primary_pairs, groups, U, toks)
    # §6.5 year since cut, §6.6 Vendi, §6.8 heterogeneity: primary measure
    E1 = torch.nn.functional.normalize(M[1]["E"].float(), dim=1)
    years = collections.defaultdict(dict)
    vendi = {}
    for p, g in groups.items():
        sb = side_mean(primary_pairs[(p, "before")])
        by_year = collections.defaultdict(list)
        for i in g["after"]:
            by_year[datetime.fromtimestamp(U[i]["date_ms"] / 1000, timezone.utc).year].append(i)
        for y, idx in by_year.items():
            if len(idx) >= 5:
                sa = [float(E1[a] @ E1[b]) for x, a in enumerate(idx) for b in idx[x + 1:] if man[a]["lang"] == man[b]["lang"]]
                if sa:
                    years[y][p] = st.mean(sa) - sb
        vendi[p] = F.P.vendi(E1[g["after"]]) / len(g["after"]) - F.P.vendi(E1[g["before"]]) / len(g["before"])
    year_res = {str(y): summarise(d) for y, d in sorted(years.items())}
    yy = [(y, v) for y, d in years.items() for v in d.values()]
    from scipy.stats import spearmanr
    rho = spearmanr([y for y, _ in yy], [v for _, v in yy]).correlation if len(yy) > 10 else None
    hetero = {}
    d1 = {p: side_mean(primary_pairs[(p, "after")]) - side_mean(primary_pairs[(p, "before")]) for p in groups}
    for kind in sorted({meta.get(p, {}).get("kind") for p in groups}):
        hetero[f"kind={kind}"] = summarise({p: v for p, v in d1.items() if meta.get(p, {}).get("kind") == kind})
    rates = sorted(meta[p]["success_rate"] for p in groups if meta.get(p, {}).get("success_rate") is not None)
    if len(rates) >= 15:
        t1, t2 = rates[len(rates) // 3], rates[2 * len(rates) // 3]
        for name, f in (("hard", lambda r: r < t1), ("medium", lambda r: t1 <= r < t2), ("easy", lambda r: r >= t2)):
            hetero[f"difficulty={name}"] = summarise({p: v for p, v in d1.items()
                                                      if meta.get(p, {}).get("success_rate") is not None and f(meta[p]["success_rate"])})
    # Holm within families on the primary measure (§6)
    fam = {"population": [("experience_reweighted",), ("returning_solvers",)],
           "other": [("length",), ("duplicates_removed",)]}
    holm_res = {}
    for fname, adjs in fam.items():
        keys = [(1, "all", ">=21", a[0]) for a in adjs] + ([(1, "all", ">=50", "none")] if fname == "other" else [])
        ps_ = [runs[k_].get("p", 1.0) for k_ in keys]
        holm_res[fname] = {"|".join(map(str, k_)): round(a, 5) for k_, a in zip(keys, holm(ps_))}
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "specification_curve.csv", "w", newline="", encoding="utf-8") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(curve[0]))
        wtr.writeheader()
        wtr.writerows(curve)
    per = [dict(problem=p, kind=meta.get(p, {}).get("kind"), n_per_side=len(g["before"]),
                sim_before=round(side_mean(primary_pairs[(p, "before")]), 4),
                sim_after=round(side_mean(primary_pairs[(p, "after")]), 4), delta=round(d1[p], 4),
                vendi_delta=round(vendi[p], 4)) for p, g in sorted(groups.items())]
    with open(out_dir / "per_problem_primary.csv", "w", newline="", encoding="utf-8") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(per[0]))
        wtr.writeheader()
        wtr.writerows(per)
    validated_runs = [c for c in curve if c["validated"] and c["median_delta"] is not None]
    prim = runs[(1, "all", ">=21", "none")]
    summary = dict(
        study=which, exclusions=excl, problems_analysed=len(groups),
        primary=prim, primary_sets={f"{s}|{t}": runs[(1, s, t, "none")] for s in sets for t in thresholds},
        population_shift={a: runs[(1, "all", ">=21", a)] for a in ("experience_reweighted", "returning_solvers")},
        mixed_model=mixed, length=runs[(1, "all", ">=21", "length")], duplicates_removed=runs[(1, "all", ">=21", "duplicates_removed")],
        threshold_ge50=runs[(1, "all", ">=50", "none")], year_since_cut=dict(per_year=year_res, spearman_rho=rho),
        vendi=summarise(vendi), heterogeneity=hetero, holm=holm_res,
        specification_curve=dict(runs=len(curve), validated_runs=len(validated_runs),
                                 validated_same_sign_as_primary=(round(sum((c["median_delta"] > 0) == (prim.get("median_delta", 0) > 0)
                                                                           for c in validated_runs) / len(validated_runs), 4)
                                                                 if validated_runs and "median_delta" in prim else None),
                                 validated_median_effect=round(st.median(c["median_delta"] for c in validated_runs), 4) if validated_runs else None),
        experience_weights={str(b): round(v, 4) for b, v in wexp.items()},
        note="Implements the pre-specified analysis plan. Aggregates only.")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    F.P.log("primary", json.dumps(prim), "sets", json.dumps(summary["primary_sets"]))
    return summary


def mixed_model(pairs, groups, U, toks):
    """pair-level model with problem fixed effects (within-problem demeaning) and problem-clustered (CR1)
    standard errors: sim ~ after + log length + log experience | problem. Used instead of a random-intercept
    model because statsmodels is not installed (plan deviation, logged)."""
    rows = []
    for (p, side), lst in pairs.items():
        for i, j, s_ in lst:
            rows.append((p, s_, float(side == "after"), math.log((toks[i] + toks[j]) / 2 + 1),
                         math.log((U[i]["experience"] + U[j]["experience"]) / 2 + 1)))
    probs = sorted({r[0] for r in rows})
    pid = {p: k for k, p in enumerate(probs)}
    g = np.array([pid[r[0]] for r in rows])
    Y = np.array([r[1] for r in rows])
    X = np.array([r[2:] for r in rows])
    def demean(v):
        sums = np.zeros((len(probs),) + v.shape[1:])
        np.add.at(sums, g, v)
        cnt = np.bincount(g, minlength=len(probs)).astype(float)
        return v - (sums / cnt.reshape((-1,) + (1,) * (v.ndim - 1)))[g]
    Yd, Xd = demean(Y), demean(X)
    beta, *_ = np.linalg.lstsq(Xd, Yd, rcond=None)
    e = Yd - Xd @ beta
    XtX_inv = np.linalg.inv(Xd.T @ Xd)
    meat = np.zeros((X.shape[1], X.shape[1]))
    for k in range(len(probs)):
        sc = Xd[g == k].T @ e[g == k]
        meat += np.outer(sc, sc)
    G, n, kx = len(probs), len(Y), X.shape[1] + len(probs)
    V = XtX_inv @ meat @ XtX_inv * (G / (G - 1)) * ((n - 1) / (n - kx))
    se = np.sqrt(np.diag(V))
    from scipy.stats import t as tdist
    p_after = float(2 * tdist.sf(abs(beta[0] / se[0]), df=G - 1))
    return dict(pairs=n, problems=G, coef_after=round(float(beta[0]), 4), se_after=round(float(se[0]), 4), p_after=p_after,
                coef_loglen=round(float(beta[1]), 4), coef_logexp=round(float(beta[2]), 4),
                model="problem fixed effects, CR1 cluster-robust SE by problem")


def main():
    mode = sys.argv[1]
    if mode == "test":
        units = load_test()
        analyse(units, "test", "challenge", ROOT / "results/aoj_same_problem_test")
    else:
        which = sys.argv[2]
        units = load_aoj(which)
        analyse(units, which, which, ROOT / f"results/aoj_same_problem/{which}")


if __name__ == "__main__":
    main()
