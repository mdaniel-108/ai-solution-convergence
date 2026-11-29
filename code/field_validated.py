"""field study (PCK 2026) with the validated measure: full measure grid, mechanism and provider.

(A) C1 grid: PCK 2026 vs pre-AI CodeNet PCK-origin problems over the 15 measures of the AOJ plan.
    Embedding measures (8) come from results/finetune/summary.json, syntax-tree
    measures (3) from ast_dolos/summary.json; token TF-IDF on anon / anon + stripped x centring (4) is
    computed here (1-3-grams, per language, truncated SVD <= 256). Output: one table with validation AUC.
(B) Mechanism: answers in hand (last AI code block of the same language family before the first
    accepted submission; extraction as in mechanism) vs the same people's accepted submissions.
(C) Source: pairs of accepted submissions whose dominant provider (and model alias) for that problem is
    the same vs different; within-problem label permutation.
(B) and (C) use the fine-tuned UniXcoder on anon + stripped (#1) and anon (#3), uncentred and own-centred,
with base UniXcoder (#5) for contrast. GPU, idle priority. Participant code, answers and embeddings stay in
the local work directory (SC_WORK); aggregates only -> results/field_validated/.

  python -I code/field_validated.py
"""
from __future__ import annotations

import collections
import json
import os
import random
import statistics as st
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finetune as F  # noqa: E402
import mechanism as M  # noqa: E402
import style_check as S  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.decomposition import TruncatedSVD  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402
from convergence_feasibility import ZIP  # noqa: E402

OUT = F.P.ROOT / "results" / "field_validated"
FT_WORK = Path(os.environ["SC_FT_WORK"])     # finetune work dir (manifest, pruned, tuned)
WORK = Path(os.environ.get("SC_WORK", "work/field_validated"))
EXT = {"C": "c", "C++": "cpp", "Java": "java"}


# ---------------------------------------------------------------- (A) grid
def tfidf_embed(texts, langs, cells):
    """block-diagonal per-language TF-IDF SVD embeddings; returns dict centre -> normalised tensor"""
    n = len(texts)
    blocks = []
    for lang in sorted(set(langs)):
        idx = [i for i in range(n) if langs[i] == lang]
        tv = TfidfVectorizer(ngram_range=(1, 3), token_pattern=r"[A-Za-z_]\w*|\d+|\S", sublinear_tf=True,
                             lowercase=False, min_df=2, dtype="float32")
        X = tv.fit_transform(texts[i] for i in idx)
        k = max(2, min(256, X.shape[0] - 1, X.shape[1] - 1))
        Z = TruncatedSVD(k, random_state=F.P.SEED).fit_transform(X)
        blocks.append((idx, Z))
    D = sum(Z.shape[1] for _, Z in blocks)
    E = torch.zeros(n, D)
    off = 0
    for idx, Z in blocks:
        E[idx, off:off + Z.shape[1]] = torch.tensor(Z, dtype=torch.float32)
        off += Z.shape[1]
    return E


def grid():
    man = json.loads((FT_WORK / "manifest.json").read_text(encoding="utf-8"))
    c1 = [m for m in man if m["study"] == "C1"]
    F.WORK = FT_WORK
    an, ap, _, _ = F.views(c1)
    row = {m["id"]: k for k, m in enumerate(c1)}
    langs = [m["lang"] for m in c1]
    out = {}
    for vname, texts in (("anon", an), ("anon_stripped", ap)):
        E = tfidf_embed([texts[m["id"]] for m in c1], langs, None)
        E = torch.nn.functional.normalize(E, dim=1)
        lengths = {m["id"]: len(texts[m["id"]].split()) for m in c1}
        r = F.c1_metrics(E, c1, row, lengths)
        for centre in ("none", "own"):
            out[f"token_tfidf|{vname}|{centre}"] = r[centre]
    ft = json.loads((F.OUT / "summary.json").read_text(encoding="utf-8"))["results"]
    cv = json.loads((F.OUT / "centred_validation.json").read_text(encoding="utf-8"))["results"]
    tv = json.loads((F.OUT / "tfidf_validation.json").read_text(encoding="utf-8"))["results"]
    ad = json.loads((F.P.ROOT / "results/ast_dolos/summary.json").read_text(encoding="utf-8"))
    rows = []
    num = {("tuned", "anon_stripped", "none"): 1, ("tuned", "anon_stripped", "own"): 2, ("tuned", "anon", "none"): 3,
           ("tuned", "anon", "own"): 4, ("base", "anon_stripped", "none"): 5, ("base", "anon_stripped", "own"): 6,
           ("base", "anon", "none"): 7, ("base", "anon", "own"): 8}
    for (mo, vi, ce), k in num.items():
        c = ft[f"{mo}|{vi}"]["c1"][ce]
        rows.append(dict(measure=k, name=f"UniXcoder {mo} | {vi} | {ce}", auc=cv[f"{mo}|{vi}|{ce}"]["auc_problem_over_person"], **c))
    for k, (vi, ce) in zip((9, 10, 14, 15), (("anon", "none"), ("anon", "own"), ("anon_stripped", "none"), ("anon_stripped", "own"))):
        rows.append(dict(measure=k, name=f"token TF-IDF | {vi} | {ce}", auc=tv[f"token_tfidf|{vi}|{ce}"]["auc_problem_over_person"],
                         **out[f"token_tfidf|{vi}|{ce}"]))
    for k, key in zip((11, 12, 13), ("ast_tfidf", "ast_shapes", "dolos")):
        c = ad["c1_pck_vs_codenet"][key]
        rows.append(dict(measure=k, name=key, auc=ad["validation"][key]["auc_problem_over_person"],
                         **{x: c[x] for x in ("pck_median", "codenet_median", "diff", "perm_p",
                                              "length_adjusted_pck_effect", "length_adjusted_perm_p")}))
    rows.sort(key=lambda r: r["measure"])
    for r in rows:
        r["validated"] = r["auc"] >= 0.7
    return rows


# ---------------------------------------------------------------- (B, C) mechanism and source
def providers():
    with zipfile.ZipFile(ZIP) as z:
        ar = [json.loads(l) for l in z.read("data/ledger/2026-11-07/attempt_requests.jsonl").decode().splitlines() if l]
        th = {t["thread_id"]: t["problem_id"] for t in
              (json.loads(l) for l in z.read("data/ledger/2026-11-07/thread_summary.jsonl").decode().splitlines() if l)}
    prov, model = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    for a in ar:
        p = th.get(a["thread_id"])
        if a.get("participant") and p:
            key = (a["participant"], str(794 + int(p[-2:])))
            prov[key][a.get("provider") or "none"] += 1
            model[key][a.get("model") or a.get("model_alias") or "none"] += 1
    top = lambda c: c.most_common(1)[0][0] if c else "none"  # noqa: E731
    return {k: top(v) for k, v in prov.items()}, {k: top(v) for k, v in model.items()}


def prepare_units():
    subs, ans = M.pck_units()  # (src, problem, lang, code, user)
    items = subs + ans
    (WORK / "in").mkdir(parents=True, exist_ok=True)
    man = []
    for i, (src, p, lang, code, u) in enumerate(items):
        f = WORK / "in" / f"{i}.{EXT[lang]}"
        f.write_text(F.NONASCII.sub("?", S.nocomment(code)), encoding="utf-8")
        man.append(dict(id=i, lang=EXT[lang], path=str(f).replace("\\", "/"), source=src, problem=p, user=u))
    (WORK / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    subprocess.run(["node", str(Path(__file__).with_name("prune.mjs")), str(WORK / "manifest.json"), str(WORK / "pruned")],
                   check=True, creationflags=0x40 if sys.platform == "win32" else 0)
    return man


def views(man):
    """anonymised and stripped views; identifier whitelist from the CodeNet items of the C1 manifest"""
    ft = json.loads((FT_WORK / "manifest.json").read_text(encoding="utf-8"))
    cn = [m for m in ft if m["study"] == "C1" and m["source"] != "PCK2026_AI"]
    lang = lambda m: {"c": "C", "cpp": "C++", "java": "Java"}[m["lang"]]  # noqa: E731
    wl = S.whitelists([("CodeNet", None, lang(m), Path(m["path"]).read_text(encoding="utf-8")) for m in cn])
    an, ap = {}, {}
    for m in man:
        raw = Path(m["path"]).read_text(encoding="utf-8")
        pr = (WORK / "pruned" / f"{m['id']}.{m['lang']}").read_text(encoding="utf-8")
        an[m["id"]] = S.make_anon(wl[lang(m)])(raw)
        ap[m["id"]] = S.make_anon(wl[lang(m)])(pr)
    return an, ap


def mean_cos(E, idx, langs):
    v = [float(E[a] @ E[b]) for x, a in enumerate(idx) for b in idx[x + 1:] if langs[a] == langs[b]]
    return st.mean(v) if v else None


def signflip(d, reps=20000, seed=1):
    rng = random.Random(seed)
    obs = abs(st.median(d))
    return round((1 + sum(abs(st.median([x if rng.random() < .5 else -x for x in d])) >= obs for _ in range(reps)))
                 / (1 + reps), 5)


def mechanism(E, man):
    langs = [m["lang"] for m in man]
    per = {}
    for p in sorted({m["problem"] for m in man}):
        s = [k for k, m in enumerate(man) if m["problem"] == p and m["source"] == "PCK2026_submission"]
        a = [k for k, m in enumerate(man) if m["problem"] == p and m["source"] == "PCK2026_AI_answer"]
        users = {man[k]["user"] for k in a}
        s_same = [k for k in s if man[k]["user"] in users]
        per[p] = dict(answers=len(a), sub_cos_same_people=mean_cos(E, s_same, langs), ans_cos=mean_cos(E, a, langs))
    d = [v["ans_cos"] - v["sub_cos_same_people"] for v in per.values()
         if v["ans_cos"] is not None and v["sub_cos_same_people"] is not None]
    return dict(problems=len(d), submissions_same_people_median=round(st.median(
        v["sub_cos_same_people"] for v in per.values() if v["sub_cos_same_people"] is not None), 4),
        answers_median=round(st.median(v["ans_cos"] for v in per.values() if v["ans_cos"] is not None), 4),
        answers_minus_submissions_median=round(st.median(d), 4), problems_answers_more_alike=sum(x > 0 for x in d),
        signflip_p=signflip(d))


def source_test(E, man, label, reps=5000):
    subs = [k for k, m in enumerate(man) if m["source"] == "PCK2026_submission"]
    byp = collections.defaultdict(list)
    for k in subs:
        byp[man[k]["problem"]].append(k)
    langs = [m["lang"] for m in man]

    def stat(lab):
        same, diff = [], []
        for p, idx in byp.items():
            for x, a in enumerate(idx):
                for b in idx[x + 1:]:
                    if langs[a] != langs[b] or "none" in (lab[a], lab[b]):
                        continue
                    (same if lab[a] == lab[b] else diff).append(float(E[a] @ E[b]))
        return (st.mean(same) - st.mean(diff)) if same and diff else None, len(same), len(diff)
    obs, ns, nd = stat(label)
    rng = random.Random(1)
    null = []
    for _ in range(reps):
        lab = dict(label)
        for p, idx in byp.items():  # permute labels within problem
            vals = [label[k] for k in idx]
            rng.shuffle(vals)
            lab.update(zip(idx, vals))
        null.append(stat(lab)[0])
    p = (1 + sum(abs(x) >= abs(obs) for x in null if x is not None)) / (1 + reps)
    return dict(same_minus_different=round(obs, 4), same_pairs=ns, different_pairs=nd, perm_p=round(p, 5))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = grid()
    F.P.log("grid", json.dumps(rows))
    man = prepare_units()
    an, ap = views(man)
    prov, model = providers()
    lab_p = {k: prov.get((m["user"], m["problem"]), "none") for k, m in enumerate(man)}
    lab_m = {k: model.get((m["user"], m["problem"]), "none") for k, m in enumerate(man)}
    models = {"base": F.load_base(),
              "tuned": (AutoTokenizer.from_pretrained(FT_WORK / "tuned"), AutoModel.from_pretrained(FT_WORK / "tuned"))}
    res = {}
    for name, (mo, texts) in {"#1 tuned|anon_stripped": ("tuned", ap), "#3 tuned|anon": ("tuned", an),
                              "#5 base|anon_stripped": ("base", ap)}.items():
        tok, model_ = models[mo]
        E0 = F.embed(model_, tok, [texts[m["id"]] for m in man])
        for centre in ("none", "own"):
            if centre == "own":
                cells = collections.defaultdict(list)
                for k, m in enumerate(man):
                    cells[(m["source"], m["lang"])].append(k)
                E = F.T.centred(E0, list(cells.values()))
            else:
                E = E0
            r = dict(mechanism=mechanism(E, man), provider=source_test(E, man, lab_p), model_alias=source_test(E, man, lab_m))
            res[f"{name}|{centre}"] = r
            F.P.log(name, centre, json.dumps(r))
    units = collections.Counter(m["source"] for m in man)
    (OUT / "summary.json").write_text(json.dumps(dict(
        c1_grid=rows, mechanism_and_source=res, units=dict(units),
        participants_with_answer_in_hand=len({m["user"] for m in man if m["source"] == "PCK2026_AI_answer"}),
        providers_seen=sorted(set(lab_p.values())), model_aliases_seen=len(set(lab_m.values())),
        note=("Field study with validated measures. c1_grid: PCK 2026 vs pre-AI CodeNet over the 15 measures "
              "(validated = AUC >= 0.7). Mechanism: AI answers in hand vs the same people's accepted submissions, per "
              "problem, sign-flip over problems. Source: same vs different dominant provider / model alias among pairs of "
              "accepted submissions, label permutation within problem (5,000). Aggregates only.")), indent=1),
        encoding="utf-8")


if __name__ == "__main__":
    main()
