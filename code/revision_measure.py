"""revision: measurement checks for the fine-tuned measure.

  (1) truncation: share of items longer than the training window (384 tokens incl. special tokens) and than
      one inference window (510 tokens), per set (training, validation, placebo, field), anonymised and stripped;
  (2) validation uncertainty: two-way cluster bootstrap (users x problems) of the validation AUC and of MAP@R
      for tuned/base x anon/stripped, and of the fine-tuning gain (#1 - #5) and the stripping gain (#1 - #3);
  (3) a fresh test pool that no earlier step used for validation or model decisions: the 100 most-solved
      all CodeNet evaluation problems (placebo and AOJ before/after problems; never in training)
      that are not in the validation pool or the field comparison, and 300 users with >= 10 of them who are
      neither training nor validation users; same metrics and bootstrap.
Code, views and embeddings stay in the work directory; aggregates only ->
results/revision/measure.json.

  SC_FT_WORK=... SC_FRESH_WORK=... python -I code/revision_measure.py
"""
from __future__ import annotations

import collections
import csv
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_pilot as P  # noqa: E402  (idle priority, 1 thread, GPU cap, offline)
import finetune as F  # noqa: E402
import placebo_validation as T  # noqa: E402
import style_check as S  # noqa: E402

import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

FT_WORK = Path(os.environ["SC_FT_WORK"])
FRESH = Path(os.environ["SC_FRESH_WORK"])
OUT = P.ROOT / "results" / "revision"
REPS = 1000


def rd(x, k=4):
    return None if x is None else round(float(x), k)


# ------------------------------------------------------------------ metrics with cluster weights
def pair_arrays(E, users, probs):
    G = (E @ E.T).numpy()
    U, Pm = np.array(users), np.array(probs)
    iu, ju = np.triu_indices(len(users), 1)
    su, sp = U[iu] == U[ju], Pm[iu] == Pm[ju]
    pos, neg = sp & ~su, su & ~sp
    keep = pos | neg
    return G[iu, ju][keep], pos[keep], iu[keep], ju[keep], su[keep], sp[keep]


def wauc(score, pos, w):
    o = np.argsort(score, kind="mergesort")
    s, p, w = score[o], pos[o], w[o]
    wn = np.where(~p, w, 0.0)
    below = np.cumsum(wn) - wn
    return float((w[p] * below[p]).sum() / (w[p].sum() * wn.sum()))


def ap_per_query(E, probs):
    G = E @ E.T
    G.fill_diagonal_(-2)
    lab = torch.tensor(probs)
    order = G.argsort(dim=1, descending=True)
    out = np.full(len(probs), np.nan)
    for i in range(len(probs)):
        R = int((lab == lab[i]).sum()) - 1
        if R >= 1:
            hit = (lab[order[i, :R]] == lab[i]).float()
            out[i] = float((hit * hit.cumsum(0) / torch.arange(1, R + 1)).sum() / R)
    return out


def boot(E_by, users, probs, seed=7):
    """E_by: name -> normalized embeddings (same items). Two-way (user x problem) cluster bootstrap."""
    uu, pp = sorted(set(users)), sorted(set(probs))
    ui = np.array([uu.index(u) for u in users])
    pi = np.array([pp.index(p) for p in probs])
    pid = [pp.index(p) for p in probs]
    arrs = {k: pair_arrays(E, users, probs) for k, E in E_by.items()}
    aps = {k: ap_per_query(E, pid) for k, E in E_by.items()}
    _, pos, iu, ju, su, sp = next(iter(arrs.values()))
    base = {k: dict(auc=wauc(a[0], pos, np.ones(len(pos))), map_at_r=float(np.nanmean(aps[k]))) for k, a in arrs.items()}
    rng = np.random.default_rng(seed)
    rep = collections.defaultdict(list)
    for _ in range(REPS):
        wu = np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu)).astype(float)
        wp = np.bincount(rng.integers(0, len(pp), len(pp)), minlength=len(pp)).astype(float)
        a_u = np.where(su, wu[ui[iu]], wu[ui[iu]] * wu[ui[ju]])
        a_p = np.where(sp, wp[pi[iu]], wp[pi[iu]] * wp[pi[ju]])
        w = a_u * a_p
        wq = wu[ui] * wp[pi]
        vals = {}
        for k, a in arrs.items():
            vals[k] = (wauc(a[0], pos, w), float(np.nansum(aps[k] * wq) / wq[~np.isnan(aps[k])].sum()))
            rep[(k, "auc")].append(vals[k][0])
            rep[(k, "map")].append(vals[k][1])
        if "tuned|anon_stripped" in vals:
            for other in ("base|anon_stripped", "tuned|anon"):
                if other in vals:
                    rep[("gain_vs_" + other, "auc")].append(vals["tuned|anon_stripped"][0] - vals[other][0])
                    rep[("gain_vs_" + other, "map")].append(vals["tuned|anon_stripped"][1] - vals[other][1])

    def ci(v):
        return [rd(np.quantile(v, .025)), rd(np.quantile(v, .975))]
    out = {}
    for k in E_by:
        out[k] = dict(auc=rd(base[k]["auc"]), auc_ci95=ci(rep[(k, "auc")]), map_at_r=rd(base[k]["map_at_r"]),
                      map_at_r_ci95=ci(rep[(k, "map")]))
    for other in ("base|anon_stripped", "tuned|anon"):
        if other in E_by and "tuned|anon_stripped" in E_by:
            out["tuned|anon_stripped minus " + other] = dict(
                auc=rd(base["tuned|anon_stripped"]["auc"] - base[other]["auc"]), auc_ci95=ci(rep[("gain_vs_" + other, "auc")]),
                map_at_r=rd(base["tuned|anon_stripped"]["map_at_r"] - base[other]["map_at_r"]),
                map_at_r_ci95=ci(rep[("gain_vs_" + other, "map")]))
    out["pairs"] = dict(same_problem_other_user=int(pos.sum()), same_user_other_problem=int((~pos).sum()),
                        users=len(uu), problems=len(pp), items=len(users), bootstrap_replicates=REPS)
    return out


def embed_views(items, an, ap):
    tok_b, base = F.load_base()
    tok_t = AutoTokenizer.from_pretrained(FT_WORK / "tuned")
    tuned = AutoModel.from_pretrained(FT_WORK / "tuned")
    E = {}
    for mname, (tok, model) in (("base", (tok_b, base)), ("tuned", (tok_t, tuned))):
        for vname, texts in (("anon", an), ("anon_stripped", ap)):
            E[f"{mname}|{vname}"] = torch.nn.functional.normalize(
                F.embed(model, tok, [texts[m["id"]] for m in items]).float(), dim=1)
        model.cpu()
        torch.cuda.empty_cache()
    return E, tok_t


# ------------------------------------------------------------------ (3) fresh pool
def build_fresh():
    man_old = json.loads((FT_WORK / "manifest.json").read_text(encoding="utf-8"))
    train_users = {m["user"] for m in man_old if m["study"] == "TRAIN"}
    train_probs = {m["problem"] for m in man_old if m["study"] == "TRAIN"}
    val_users = {m["user"] for m in man_old if m["study"] == "VAL"}
    val_probs = {m["problem"] for m in man_old if m["study"] == "VAL"}
    c1_probs = {m["problem"] for m in man_old if m["study"] == "C1"}
    first = T.first_cpp()
    # evaluation problems never used in training: placebo and AOJ before/after problems
    pl_probs = {m["problem"] for m in man_old if m["study"] == "PL"}
    rows = csv.DictReader(open(P.ROOT / "results/aoj_public_all/per_problem.csv", encoding="utf-8"))
    aoj_probs = {"p" + r["problem"].zfill(5) for r in rows if r["problem"].isdigit()
                 and int(r["before_public_users_cpp"]) >= 21 and int(r["after_public_users_cpp"]) >= 21}
    cand = (pl_probs | aoj_probs) - train_probs - val_probs - c1_probs
    by_p = collections.Counter(p for (u, p) in first if p in cand)
    top = set(by_p)  # all untouched evaluation problems (the 100 most-solved leave too few unseen users)
    per_u = collections.defaultdict(list)
    for (u, p), m in first.items():
        if p in top and u not in train_users and u not in val_users:
            per_u[u].append((p, m["submission_id"]))
    # the most active solvers are training users; lower the per-user minimum until enough users remain
    for k in range(T.VAL_MIN_SOLVED, 2, -1):
        users = sorted(u for u, l in per_u.items() if len(l) >= k)
        P.log("fresh: users with >=", k, "problems:", len(users))
        if len(users) >= T.VAL_USERS:
            break
    min_solved = k
    rng = random.Random(20261130)
    users = rng.sample(users, min(T.VAL_USERS, len(users)))
    sel = [(u, p, s) for u in users for p, s in sorted(per_u[u])]
    code = T.fetch_code(sorted(s for *_, s in sel))
    (FRESH / "in").mkdir(parents=True, exist_ok=True)
    man = []
    for u, p, s in sel:
        if s in code:
            i = len(man)
            f = FRESH / "in" / f"{i}.cpp"
            f.write_text(F.NONASCII.sub("?", S.nocomment(code[s])), encoding="utf-8")
            man.append(dict(id=i, lang="cpp", path=str(f).replace("\\", "/"), study="FRESH", user=u, problem=p))
    (FRESH / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    subprocess.run(["node", str(Path(__file__).with_name("prune.mjs")), str(FRESH / "manifest.json"),
                    str(FRESH / "pruned")], check=True, creationflags=0x40 if sys.platform == "win32" else 0)
    return man, dict(min_problems_per_user=min_solved, candidate_problems=len(cand), problems=len(top), users=len(users), items=len(man),
                     overlap_train_problems=len(top & train_probs), overlap_val_problems=len(top & val_probs),
                     overlap_train_or_val_users=len(set(users) & (train_users | val_users)))


def truncation(tok, items, an, ap, label):
    out = {}
    for vname, texts in (("anon", an), ("anon_stripped", ap)):
        n = [len(tok(texts[m["id"]], add_special_tokens=False)["input_ids"]) for m in items]
        out[vname] = dict(items=len(n), over_382=rd(sum(x > 382 for x in n) / len(n), 3),
                          over_510=rd(sum(x > 510 for x in n) / len(n), 3), median_tokens=int(np.median(n)))
    return {label: out}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    part = OUT / "measure_partial.json"
    if len(sys.argv) > 1 and sys.argv[1] == "fresh" and part.exists():
        res = json.loads(part.read_text(encoding="utf-8"))
        return fresh_only(res)
    man = json.loads((FT_WORK / "manifest.json").read_text(encoding="utf-8"))
    F.WORK = FT_WORK
    # truncation on the original manifest (training items included)
    an, ap, _, _ = F.views(man)
    tok_t = AutoTokenizer.from_pretrained(FT_WORK / "tuned")
    trunc = {}
    for label, sel in (("training", [m for m in man if m["study"] == "TRAIN"]),
                       ("validation", [m for m in man if m["study"] == "VAL"]),
                       ("placebo", [m for m in man if m["study"] == "PL"]),
                       ("field_pck2026", [m for m in man if m["study"] == "C1" and m["source"] == "PCK2026_AI"]),
                       ("field_codenet", [m for m in man if m["study"] == "C1" and m["source"] != "PCK2026_AI"])):
        trunc.update(truncation(tok_t, sel, an, ap, label))
    res["truncation"] = trunc
    P.log("truncation", json.dumps(trunc))
    # (2) validation pool, cluster bootstrap (views as in finetune.evaluate: whitelist from the evaluation set)
    ev = [m for m in man if m["study"] in ("C1", "VAL", "PL")]
    an, ap, _, _ = F.views(ev)
    val = [m for m in ev if m["study"] == "VAL"]
    E, _ = embed_views(val, an, ap)
    res["validation_pool"] = boot(E, [m["user"] for m in val], [m["problem"] for m in val])
    P.log("validation", json.dumps(res["validation_pool"]))
    part.write_text(json.dumps(res), encoding="utf-8")
    fresh_only(res)


def fresh_only(res):
    tok_t = AutoTokenizer.from_pretrained(FT_WORK / "tuned")
    # (3) fresh pool
    fman, info = build_fresh()
    F.WORK = FRESH
    an, ap, _, _ = F.views(fman)
    E, _ = embed_views(fman, an, ap)
    res["fresh_pool"] = boot(E, [m["user"] for m in fman], [m["problem"] for m in fman])
    res["fresh_pool"]["construction"] = info
    res["fresh_pool"]["truncation"] = truncation(tok_t, fman, an, ap, "fresh")["fresh"]
    P.log("fresh", json.dumps(res["fresh_pool"]))
    res["note"] = ("AUC: same problem/other user over same user/other problem. Two-way cluster bootstrap over users "
                   "and problems (pair weight = product of the multiplicities of the distinct users and of the distinct "
                   "problems involved); MAP@R CI from per-query average precision weighted the same way (queries fixed). "
                   "Inference embeds programs in 510-token windows (length-weighted mean), so no evaluation code is "
                   "truncated; only training items are cut at 384 tokens.")
    (OUT / "measure.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def first_window():
    """(4) field gap with every program cut to its first 510-token window (truncation sensitivity)."""
    import statistics as st
    man = json.loads((FT_WORK / "manifest.json").read_text(encoding="utf-8"))
    F.WORK = FT_WORK
    ev = [m for m in man if m["study"] in ("C1", "VAL", "PL")]
    an, ap, _, _ = F.views(ev)
    c1 = [m for m in ev if m["study"] == "C1"]
    tok = AutoTokenizer.from_pretrained(FT_WORK / "tuned")
    model = AutoModel.from_pretrained(FT_WORK / "tuned")
    out = {}
    for label, cut in (("full_windows", None), ("first_window_only", 510)):
        texts = [ap[m["id"]] for m in c1]
        if cut:
            texts = [tok.decode(tok(t, add_special_tokens=False)["input_ids"][:cut]) for t in texts]
        E = torch.nn.functional.normalize(F.embed(model, tok, texts).float(), dim=1)
        cells = collections.defaultdict(list)
        for k, m in enumerate(c1):
            cells[(m["source"] == "PCK2026_AI", m["problem"])].append(k)
        S = {}
        for key, idx in cells.items():
            v = [float(E[a] @ E[b]) for x, a in enumerate(idx) for b in idx[x + 1:] if c1[a]["lang"] == c1[b]["lang"]]
            if v:
                S[key] = st.mean(v)
        L = {key: st.median(len(ap[c1[k]["id"]].split()) for k in idx) for key, idx in cells.items()}
        keys = sorted(S)
        g = np.array([float(k[0]) for k in keys])
        y = np.array([S[k] for k in keys])
        lx = np.log1p(np.array([L[k] for k in keys]))

        def stats(ix):
            gp, yp = g[ix], y[ix]
            gap = float(np.median(yp[gp == 1]) - np.median(yp[gp == 0]))
            X = np.column_stack([np.ones(len(ix)), gp, lx[ix]])
            return gap, float(np.linalg.lstsq(X, yp, rcond=None)[0][1])
        g0, b0 = stats(np.arange(len(keys)))
        rng = np.random.default_rng(3)
        ip, ic = np.where(g == 1)[0], np.where(g == 0)[0]
        bs = np.array([stats(np.r_[rng.choice(ip, len(ip)), rng.choice(ic, len(ic))]) for _ in range(5000)])
        null = [abs(float(np.median(z[:len(ip)]) - np.median(z[len(ip):]))) for z in (rng.permutation(y) for _ in range(20000))]
        out[label] = dict(pck_median=rd(np.median(y[g == 1])), codenet_median=rd(np.median(y[g == 0])), gap=rd(g0),
                          gap_ci95=[rd(np.quantile(bs[:, 0], .025)), rd(np.quantile(bs[:, 0], .975))],
                          gap_perm_p=rd((1 + sum(x >= abs(g0) - 1e-12 for x in null)) / 20001, 5),
                          length_adjusted=rd(b0), length_adjusted_ci95=[rd(np.quantile(bs[:, 1], .025)), rd(np.quantile(bs[:, 1], .975))])
    res = json.loads((OUT / "measure.json").read_text(encoding="utf-8"))
    res["field_truncation_sensitivity"] = out
    (OUT / "measure.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    P.log("window", json.dumps(out))


if __name__ == "__main__":
    first_window() if len(sys.argv) > 1 and sys.argv[1] == "window" else main()
