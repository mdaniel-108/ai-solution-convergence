"""structure-level similarity: syntax trees (tree-sitter) and Dolos.

Three studies, the same units as before:
  C1  PCK 2026 vs pre-AI CodeNet, PCK-origin problems (the 994 solutions of gpu_pilot.load)
  PL  placebo cuts 2014/2016/2018 on pre-AI CodeNet C++ (units of placebo_validation)
  VAL validation: 60 users of the validation pool with all their solutions (one Dolos group)
Measures (programs are parsed, never run):
  ast_tfidf   cosine of TF-IDF over 1-4-grams of the pre-order named-node-type sequence
  ast_shapes  Jaccard of the sets of depth-2/3 subtree shapes (node types only)
  dolos       Dolos 3.6 pair similarity (winnowed k-grams over the syntax-tree token stream;
              defaults k = 23, window 17); pairs Dolos does not report share no fingerprint (= 0)
Comments and boilerplate (includes, using, imports) are left out of the syntax-tree measures;
node types carry no identifier text, so these views are identifier-free by construction.

Files, trees and pair tables stay in the local work directory (SC_WORK); aggregates only ->
results/ast_dolos/.

  python -I code/ast_dolos.py prepare   # write files + manifest
  python -I code/ast_dolos.py run       # node helper, idle priority
  python -I code/ast_dolos.py analyse
"""
from __future__ import annotations

import collections
import csv
import json
import math
import os
import random
import statistics as st
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_pilot as P  # noqa: E402  (data loader; idle priority, one thread)
import placebo_validation as T  # noqa: E402
import style_check as S  # noqa: E402

WORK = Path(os.environ.get("SC_WORK", "work/ast_dolos"))
OUT = P.ROOT / "results" / "ast_dolos"
EXT = {"C": "c", "C++": "cpp", "Java": "java"}
VAL_USERS = 60
MEASURES = ("ast_tfidf", "ast_shapes", "dolos")


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    man = []

    def add(study, group, lang, code, **meta):
        i = len(man)
        d = WORK / "src" / f"{i // 1000:03d}"
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{i:06d}.{EXT[lang]}"
        f.write_text(code, encoding="utf-8", errors="ignore")
        man.append(dict(id=i, lang=EXT[lang], path=str(f).replace("\\", "/"), group=f"{study}|{group}", study=study, **meta))

    for src, prob, lang, code in P.load():
        add("C1", f"{src}|{prob}", lang, code, source=src, problem=prob)
    first = T.first_cpp()
    placebo, val, meta = T.build_units(first)
    rng = random.Random(P.SEED)
    users = sorted({u for u, _ in val})
    keep = set(rng.sample(users, VAL_USERS))
    val = [(u, s) for u, s in val if u in keep]
    code = T.fetch_code(sorted({s for l in placebo.values() for s in l} | {s for _, s in val}))
    for (cut, prob, side), sids in sorted(placebo.items()):
        for s in sids:
            if s in code:
                add("PL", f"{cut}|{prob}|{side}", "C++", code[s], cut=cut, problem=prob, side=side)
    for u, s in val:
        if s in code:
            add("VAL", "pool", "C++", code[s], user=u, problem=meta[s][1])
    (WORK / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    P.log("manifest", collections.Counter(m["study"] for m in man))


def run():
    flags = 0x40 if sys.platform == "win32" else 0  # IDLE_PRIORITY_CLASS
    subprocess.run(["node", str(Path(__file__).with_name("ast_dolos.mjs")), str(WORK / "manifest.json"),
                    str(WORK / "out")], check=True, creationflags=flags)


# ---------------------------------------------------------------- analysis
def load_measures(man):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    import scipy.sparse as sp
    ast = {}
    with open(WORK / "out" / "ast.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            ast[r["id"]] = r
    ids = [m["id"] for m in man]
    tf = {}
    for lang in ("c", "cpp", "java"):
        L = [m["id"] for m in man if m["lang"] == lang and ast[m["id"]]["nodes"] > 0]
        if L:
            tv = TfidfVectorizer(ngram_range=(1, 4), token_pattern=r"\S+", sublinear_tf=True, lowercase=False,
                                 min_df=2, dtype=np.float32)
            X = tv.fit_transform(ast[i]["seq"] for i in L)
            for i, row in zip(L, X):
                tf[i] = row
    vocab = {}
    rows, cols = [], []
    for k, i in enumerate(ids):
        for s in ast[i]["shapes"]:
            rows.append(k)
            cols.append(vocab.setdefault(s, len(vocab)))
    B = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(ids), len(vocab)))
    B.data[:] = 1
    pos = {i: k for k, i in enumerate(ids)}
    lang_of = {m["id"]: m["lang"] for m in man}
    sizes = np.asarray(B.sum(1)).ravel()
    dol = collections.defaultdict(dict)
    with open(WORK / "out" / "dolos.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            a, b = int(r["left"]), int(r["right"])
            dol[a][b] = dol[b][a] = float(r["similarity"])

    def pair_matrix(idx):
        """similarity matrices (n x n) of the three measures for a list of ids"""
        n = len(idx)
        M = np.full((n, n), np.nan)  # cross-language pairs stay NaN (never compared)
        for lang in {lang_of[i] for i in idx}:
            sel = [x for x, i in enumerate(idx) if lang_of[i] == lang and i in tf]
            if sel:
                Xt = normalize(sp.vstack([tf[idx[x]] for x in sel]))
                M[np.ix_(sel, sel)] = (Xt @ Xt.T).toarray()
        out = {"ast_tfidf": M}
        Bi = B[[pos[i] for i in idx]]
        inter = (Bi @ Bi.T).toarray()
        s = sizes[[pos[i] for i in idx]]
        union = s[:, None] + s[None, :] - inter
        out["ast_shapes"] = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
        D = np.zeros((n, n))
        for x, i in enumerate(idx):
            di = dol.get(i, {})
            for y, j in enumerate(idx):
                D[x, y] = di.get(j, 0.0)
        out["dolos"] = D
        return out

    return ast, pair_matrix


def mean_upper(M, langs):
    n = len(langs)
    v = [M[a, b] for a in range(n) for b in range(a + 1, n) if langs[a] == langs[b] and not math.isnan(M[a, b])]
    return float(st.mean(map(float, v))) if v else None


def c1(man, ast, pm):
    groups = collections.defaultdict(list)
    for m in man:
        if m["study"] == "C1":
            groups[(m["source"], m["problem"])].append(m)
    per = []
    for (src, prob), ms in sorted(groups.items()):
        M = pm([m["id"] for m in ms])
        langs = [m["lang"] for m in ms]
        per.append(dict(source=src, problem=prob, n=len(ms),
                        median_nodes=st.median(ast[m["id"]]["nodes"] for m in ms),
                        **{k: round(mean_upper(M[k], langs), 4) for k in MEASURES}))
    res = {}
    for k in MEASURES:
        a = [r[k] for r in per if r["source"] == "PCK2026_AI"]
        b = [r[k] for r in per if r["source"] != "PCK2026_AI"]
        d, p = S.perm_p(a, b)
        # length adjustment: OLS over problems, similarity ~ 1 + log(median nodes) + PCK; permute the PCK label
        y = np.array([r[k] for r in per])
        L = np.log([max(r["median_nodes"], 1) for r in per])
        g = np.array([r["source"] == "PCK2026_AI" for r in per], float)

        def coef(gg):
            X = np.column_stack([np.ones_like(L), L, gg])
            return float(np.linalg.lstsq(X, y, rcond=None)[0][2])
        c = coef(g)
        rng = np.random.default_rng(1)
        null = [coef(rng.permutation(g)) for _ in range(20000)]
        res[k] = dict(pck_median=round(st.median(a), 4), codenet_median=round(st.median(b), 4), diff=d, perm_p=p,
                      pck_above_codenet_max=sum(x > max(b) for x in a), pck_problems=len(a), codenet_problems=len(b),
                      length_adjusted_pck_effect=round(c, 4),
                      length_adjusted_perm_p=round((1 + sum(abs(x) >= abs(c) for x in null)) / (1 + len(null)), 5))
    return res, per


def placebo(man, pm):
    groups = collections.defaultdict(list)
    for m in man:
        if m["study"] == "PL":
            groups[(m["cut"], m["problem"], m["side"])].append(m["id"])
    vals = {}
    for key, idx in groups.items():
        M = pm(idx)
        vals[key] = {k: mean_upper(M[k], ["cpp"] * len(idx)) for k in MEASURES}
    res, per = {}, []
    for k in MEASURES:
        out = {}
        for cut in T.CUTS:
            d = []
            for (c, p, s) in groups:
                if c == cut and s == "early" and (c, p, "late") in vals:
                    e, l = vals[(c, p, "early")][k], vals[(c, p, "late")][k]
                    if e is not None and l is not None:
                        d.append(l - e)
                        per.append(dict(measure=k, cut=cut, problem=p, early=round(e, 4), late=round(l, 4)))
            out[str(cut)] = dict(problems=len(d), median_late_minus_early=round(st.median(d), 4), ci95=T.boot_ci(d),
                                 share_positive=round(sum(x > 0 for x in d) / len(d), 4),
                                 abs_p95=round(sorted(abs(x) for x in d)[int(0.95 * len(d)) - 1], 4))
        res[k] = out
    return res, per


def validation(man, pm):
    from sklearn.metrics import roc_auc_score
    ms = [m for m in man if m["study"] == "VAL"]
    idx = [m["id"] for m in ms]
    users = np.array([m["user"] for m in ms])
    probs = np.array([m["problem"] for m in ms])
    M = pm(idx)
    same_u, same_p = users[:, None] == users[None, :], probs[:, None] == probs[None, :]
    upper = np.triu(np.ones((len(idx), len(idx)), bool), 1)
    res = {}
    for k in MEASURES:
        G = M[k]
        sp_, su, nn = G[same_p & ~same_u & upper], G[same_u & ~same_p & upper], G[~same_u & ~same_p & upper]
        # MAP@R of same-problem retrieval
        aps = []
        for i in range(len(idx)):
            R = int(same_p[i].sum()) - 1
            if R < 1:
                continue
            row = G[i].copy()
            row[i] = -np.inf
            top = np.argsort(-row, kind="stable")[:R]
            hit = same_p[i, top].astype(float)
            aps.append(float((hit * np.cumsum(hit) / np.arange(1, R + 1)).sum() / R))
        res[k] = dict(map_at_r=round(st.mean(aps), 4), same_problem_other_user=round(float(sp_.mean()), 4),
                      same_user_other_problem=round(float(su.mean()), 4),
                      other_user_other_problem=round(float(nn.mean()), 4),
                      auc_problem_over_person=round(float(roc_auc_score(
                          np.r_[np.ones(len(sp_)), np.zeros(len(su))], np.r_[sp_, su])), 4),
                      pairs=dict(sp=int(len(sp_)), su=int(len(su)), nn=int(len(nn))))
    return res, dict(solutions=len(idx), users=len(set(users)), problems=len(set(probs)))


def analyse():
    man = json.loads((WORK / "manifest.json").read_text(encoding="utf-8"))
    ast, pm = load_measures(man)
    fails = collections.Counter((m["study"], m.get("source", ""), ast[m["id"]]["nodes"] == 0) for m in man)
    errs = collections.Counter((m["study"], m.get("source", ""), bool(ast[m["id"]]["errors"])) for m in man)
    r1, per1 = c1(man, ast, pm)
    # robustness: macro-heavy contest code often leaves tree-sitter error nodes; repeat on clean parses only
    r1_clean, _ = c1([m for m in man if m["study"] != "C1" or not ast[m["id"]]["errors"]], ast, pm)
    P.log("C1 error-free parses", json.dumps(r1_clean, default=lambda x: x.item()))
    P.log("C1", json.dumps(r1, default=lambda x: x.item()))
    r2, per2 = placebo(man, pm)
    P.log("placebo", json.dumps(r2, default=lambda x: x.item()))
    r3, info = validation(man, pm)
    P.log("validation", json.dumps(r3, default=lambda x: x.item()))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("c1_per_problem.csv", per1), ("placebo_per_problem.csv", per2)):
        with open(OUT / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (OUT / "summary.json").write_text(json.dumps(dict(
        c1_pck_vs_codenet=r1, c1_error_free_parses_only=r1_clean, placebo=r2, validation=r3, validation_pool=info,
        parse_empty=[dict(study=a, source=b, empty=c, n=n) for (a, b, c), n in sorted(fails.items())],
        parse_with_error_nodes=[dict(study=a, source=b, has_error=c, n=n) for (a, b, c), n in sorted(errs.items())],
        note=("Syntax trees by tree-sitter (Dolos 3.6 grammars); ast_tfidf = TF-IDF 1-4-grams of node types; "
              "ast_shapes = Jaccard of depth-2/3 subtree shapes; dolos = Dolos pair similarity (k = 23, window 17). "
              "C1: same-language mean pairwise similarity per problem, permutation over problems (20,000) and "
              "OLS length adjustment on log median node count. Placebo: late minus early per problem (C++). "
              "Validation: 60 users' C++ solutions. Aggregates only.")), indent=1, default=lambda x: x.item()), encoding="utf-8")


if __name__ == "__main__":
    {"prepare": prepare, "run": run, "analyse": analyse}[sys.argv[1]]()
