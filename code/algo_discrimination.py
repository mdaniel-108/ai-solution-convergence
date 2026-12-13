"""revision: does the similarity measure separate algorithms within a problem?

Within one problem (so problem identity is constant), pairs of solutions that use the same algorithm should be
more similar than pairs that use different algorithms. Two labelled sources:
  divalgo  DivAlgo human pools (Jangra and Muresan, arXiv:2610.19157; CC BY 4.0; Code-Contests-Plus C++ solutions),
           test split, ontology labels (paradigm, technique, data structures) from the DivAlgo LLM labeller;
  codenet  public pre-AI CodeNet AOJ C++ solutions labelled with the same ontology by two language-model coders and an
           adjudicator (labels file written by the coding step).
Pair classes within a problem:
  same       identical paradigm and technique sets
  different  no shared paradigm and no shared technique
  (pairs with partial overlap are left out of the strict contrast; a loose contrast uses identical vs not identical)
Metrics per measure: within-problem AUC (same over different), pooled over problems and as the mean of per-problem
AUCs, with a problem bootstrap. Measures: fine-tuned and base UniXcoder on the anonymised and stripped views
(#1, #3, #5, #7) and token TF-IDF on the stripped view (#14).
Code and embeddings stay in the work directory; aggregates only ->
results/algorithm_discrimination/<source>.json

  SC_FT_WORK=... SC_ALGO_WORK=... python -I code/algo_discrimination.py prepare divalgo
  SC_FT_WORK=... SC_ALGO_WORK=... python -I code/algo_discrimination.py score divalgo
  (codenet: `sample codenet` writes the coding batches; after coding, `prepare codenet` and `score codenet`)
"""
from __future__ import annotations

import collections
import gzip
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
import style_check as S  # noqa: E402

import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

FT_WORK = Path(os.environ["SC_FT_WORK"])
WORK = Path(os.environ["SC_ALGO_WORK"])
OUT = P.ROOT / "results" / "algorithm_discrimination"
DIVALGO = Path(os.environ.get("SC_DIVALGO", "work/divalgo/human_pools_test.jsonl.gz"))
REPS = 2000


def rd(x, k=4):
    return None if x is None else round(float(x), k)


def sig(lab):
    return tuple(sorted(lab.get("paradigm") or [])), tuple(sorted(lab.get("technique") or []))


# ------------------------------------------------------------------ prepare
def write_manifest(src, rows):
    w = WORK / src
    (w / "in").mkdir(parents=True, exist_ok=True)
    man = []
    for prob, code, lab in rows:
        i = len(man)
        f = w / "in" / f"{i}.cpp"
        f.write_text(F.NONASCII.sub("?", S.nocomment(code)), encoding="utf-8")
        man.append(dict(id=i, lang="cpp", path=str(f).replace("\\", "/"), problem=prob,
                        paradigm=sorted(lab.get("paradigm") or []), technique=sorted(lab.get("technique") or [])))
    (w / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    subprocess.run(["node", str(Path(__file__).with_name("prune.mjs")), str(w / "manifest.json"), str(w / "pruned")],
                   check=True, creationflags=0x40 if sys.platform == "win32" else 0)
    P.log(src, "items", len(man), "problems", len({m["problem"] for m in man}))


def prepare(src):
    if src == "divalgo":
        rows = []
        with gzip.open(DIVALGO, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("ontology_label") and not r.get("is_reference") and r["code"].strip():
                    rows.append((r["inst_id"], r["code"], r["ontology_label"]))
    else:
        labels = json.loads((WORK / "codenet" / "labels_adjudicated.json").read_text(encoding="utf-8"))
        code = json.loads((WORK / "codenet" / "sample_code.json").read_text(encoding="utf-8"))
        rows = [(code[k]["problem"], code[k]["code"], labels[k]) for k in sorted(labels) if k in code]
    write_manifest(src, rows)


# ------------------------------------------------------------------ CodeNet sample for label coding
def sample_codenet():
    """Problems of the validation pool (never in training); up to 10 users' first accepted C++ solutions each."""
    import placebo_validation as T
    man = json.loads((FT_WORK / "manifest.json").read_text(encoding="utf-8"))
    val = [m for m in man if m["study"] == "VAL"]
    by = collections.defaultdict(list)
    for m in val:
        by[m["problem"]].append(m)
    rng = random.Random(20261130)
    # non-trivial problems: median length of the comments-removed code >= 25 lines
    lines = {p: sorted(len(Path(m["path"]).read_text(encoding="utf-8").splitlines()) for m in ms) for p, ms in by.items()}
    cand = sorted(p for p, v in lines.items() if v[len(v) // 2] >= 25 and len(by[p]) >= 10)
    probs = rng.sample(cand, min(30, len(cand)))
    out, k = {}, 0
    w = WORK / "codenet"
    w.mkdir(parents=True, exist_ok=True)
    for p in sorted(probs):
        for m in rng.sample(by[p], 10):
            out[f"c{k:04d}"] = dict(problem=p, code=Path(m["path"]).read_text(encoding="utf-8"))
            k += 1
    (w / "sample_code.json").write_text(json.dumps(out), encoding="utf-8")
    # coding batches: one file per batch, problems grouped, programs in random order within a problem
    keys = sorted(out, key=lambda x: (out[x]["problem"], rng.random()))
    pl = sorted({out[x]["problem"] for x in keys})
    for b in range(3):
        bp = set(pl[b::3])
        txt = []
        for x in keys:
            if out[x]["problem"] in bp:
                txt.append(f"### PROGRAM {x} | PROBLEM {out[x]['problem']}\n```cpp\n{out[x]['code']}\n```\n")
        (w / f"batch_{b + 1}.md").write_text("\n".join(txt), encoding="utf-8")
    P.log("codenet sample", len(out), "programs", len(probs), "problems", "candidates", len(cand))


# ------------------------------------------------------------------ inter-coder agreement and adjudication
def kappa(a, b):
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def agree():
    """Agreement of LLM Coder 1 and 2; writes the adjudication batch, or merges the adjudicated labels."""
    w = WORK / "codenet"
    code = json.loads((w / "sample_code.json").read_text(encoding="utf-8"))
    c1, c2 = {}, {}
    for b in (1, 2, 3):
        c1.update(json.loads((w / f"coder1_batch{b}.json").read_text(encoding="utf-8")))
        c2.update(json.loads((w / f"coder2_batch{b}.json").read_text(encoding="utf-8")))
    ids = sorted(code)
    missing = [k for k in ids if k not in c1 or k not in c2]
    same_sig = [k for k in ids if k in c1 and k in c2 and sig(c1[k]) == sig(c2[k])]
    # pair-level agreement on the strict class (same / different / partial) within problems
    by = collections.defaultdict(list)
    for k in ids:
        by[code[k]["problem"]].append(k)

    def cls(L, a, b):
        sa, sb = sig(L[a]), sig(L[b])
        if sa == sb:
            return "same"
        if not set(sa[0]) & set(sb[0]) and not set(sa[1]) & set(sb[1]):
            return "different"
        return "partial"
    pa, pb = [], []
    for ks in by.values():
        for x, a in enumerate(ks):
            for b in ks[x + 1:]:
                if a in c1 and b in c1 and a in c2 and b in c2:
                    pa.append(cls(c1, a, b))
                    pb.append(cls(c2, a, b))
    stats = dict(programs=len(ids), missing=len(missing), identical_paradigm_technique=len(same_sig),
                 identical_share=rd(len(same_sig) / len(ids), 3), pairs=len(pa),
                 pair_class_agreement=rd(sum(x == y for x, y in zip(pa, pb)) / len(pa), 3),
                 pair_class_kappa=rd(kappa(pa, pb), 3),
                 same_vs_not_kappa=rd(kappa([x == "same" for x in pa], [y == "same" for y in pb]), 3))
    adj_file = w / "adjudicator_labels.json"
    if adj_file.exists():
        adj = json.loads(adj_file.read_text(encoding="utf-8"))
        final = {k: (c1[k] if k in same_sig else adj.get(k)) for k in ids}
        final = {k: v for k, v in final.items() if v}
        (w / "labels_adjudicated.json").write_text(json.dumps(final), encoding="utf-8")
        stats["adjudicated"] = len(ids) - len(same_sig)
        stats["final_labels"] = len(final)
    else:
        dis = [k for k in ids if k not in same_sig]
        txt = []
        for k in sorted(dis, key=lambda k: (code[k]["problem"], k)):
            txt.append(f"### PROGRAM {k} | PROBLEM {code[k]['problem']}\n"
                       f"LLM Coder 1: {json.dumps({f: c1.get(k, {}).get(f) for f in ('paradigm', 'technique', 'notes')})}\n"
                       f"LLM Coder 2: {json.dumps({f: c2.get(k, {}).get(f) for f in ('paradigm', 'technique', 'notes')})}\n"
                       f"```cpp\n{code[k]['code']}\n```\n")
        # agreed programs of the same problems, for consistency of the final labels
        ctx = [f"{k} | PROBLEM {code[k]['problem']} | agreed: {json.dumps({f: c1[k].get(f) for f in ('paradigm', 'technique')})}"
               for k in sorted(same_sig, key=lambda k: (code[k]["problem"], k))]
        (w / "adjudication_batch.md").write_text("\n".join(txt) + "\n\n## Agreed labels (context)\n" + "\n".join(ctx),
                                                  encoding="utf-8")
        stats["to_adjudicate"] = len(dis)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "codenet_coding_agreement.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))


# ------------------------------------------------------------------ score
def pair_classes(man):
    by = collections.defaultdict(list)
    for k, m in enumerate(man):
        by[m["problem"]].append(k)
    pairs = []  # (problem, a, b, cls) cls: 1 same, 0 different (strict), -1 partial
    for p, idx in by.items():
        for x, a in enumerate(idx):
            for b in idx[x + 1:]:
                ma, mb = man[a], man[b]
                if (ma["paradigm"], ma["technique"]) == (mb["paradigm"], mb["technique"]):
                    c = 1
                elif not set(ma["paradigm"]) & set(mb["paradigm"]) and not set(ma["technique"]) & set(mb["technique"]):
                    c = 0
                else:
                    c = -1
                pairs.append((p, a, b, c))
    return pairs


def auc(s, y):
    o = np.argsort(s, kind="mergesort")
    s, y = s[o], y[o]
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt)
    rank = (csum - (cnt - 1) / 2)[inv]
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((rank[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def score(src):
    w = WORK / src
    man = json.loads((w / "manifest.json").read_text(encoding="utf-8"))
    F.WORK = w
    an, ap, _, _ = F.views(man)
    tok_b, base = F.load_base()
    tok_t = AutoTokenizer.from_pretrained(FT_WORK / "tuned")
    tuned = AutoModel.from_pretrained(FT_WORK / "tuned")
    E = {}
    for mname, (tok, model) in (("tuned", (tok_t, tuned)), ("base", (tok_b, base))):
        for vname, texts in (("anon_stripped", ap), ("anon", an)):
            E[f"{mname}|{vname}"] = torch.nn.functional.normalize(
                F.embed(model, tok, [texts[m["id"]] for m in man]).float(), dim=1).numpy()
        model.cpu()
        torch.cuda.empty_cache()
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    X = TfidfVectorizer(ngram_range=(1, 3), token_pattern=r"[A-Za-z_]\w*|\d+|\S", sublinear_tf=True).fit_transform(
        [ap[m["id"]] for m in man])
    Z = TruncatedSVD(min(256, X.shape[1] - 1), random_state=0).fit_transform(X)
    E["tfidf|anon_stripped"] = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    num = {"tuned|anon_stripped": "#1", "tuned|anon": "#3", "base|anon_stripped": "#5", "base|anon": "#7",
           "tfidf|anon_stripped": "#14"}
    pairs = pair_classes(man)
    if os.environ.get("SC_ALGO_DUMP"):  # per-pair similarities of measure #1 for the cluster calibration
        pa, pb = np.array([a for _, a, _, _ in pairs]), np.array([b for _, _, b, _ in pairs])
        M1 = E["tuned|anon_stripped"]
        sig_id = {s: k for k, s in enumerate(sorted({(tuple(m["paradigm"]), tuple(m["technique"])) for m in man}))}
        np.savez_compressed(w / "pairs_measure1.npz", problem=np.array([p for p, *_ in pairs]), a=pa, b=pb,
                            cls=np.array([c for *_, c in pairs]), sim=(M1[pa] * M1[pb]).sum(1).astype(np.float32),
                            item_problem=np.array([m["problem"] for m in man]),
                            item_sig=np.array([sig_id[(tuple(m["paradigm"]), tuple(m["technique"]))] for m in man]))
    A = np.array([a for _, a, _, _ in pairs])
    Bb = np.array([b for _, _, b, _ in pairs])
    C = np.array([c for *_, c in pairs])
    probs = sorted({p for p, *_ in pairs})
    pid = {p: i for i, p in enumerate(probs)}
    Pi = np.array([pid[p] for p, *_ in pairs])
    # problems usable for the strict contrast: at least one same and one different pair
    has = collections.defaultdict(set)
    for p, _, _, c in pairs:
        has[p].add(c)
    strict_ok = np.array([{0, 1} <= has[p] for p, *_ in pairs])
    loose_ok = np.array([1 in has[p] and (0 in has[p] or -1 in has[p]) for p, *_ in pairs])
    res = dict(items=len(man), problems=len(probs),
               pairs=dict(same=int((C == 1).sum()), different_strict=int((C == 0).sum()), partial=int((C == -1).sum())),
               problems_strict=len({p for p in probs if {0, 1} <= has[p]}),
               problems_loose=len({p for p in probs if 1 in has[p] and (0 in has[p] or -1 in has[p])}),
               measures={})
    rng = np.random.default_rng(11)
    boots = [rng.integers(0, len(probs), len(probs)) for _ in range(REPS)]
    PERP = {}
    for key, M in E.items():
        s = (M[A] * M[Bb]).sum(1)
        out = {}
        for label, mask, ylab in (("strict", strict_ok & (C >= 0), C == 1), ("loose", loose_ok, C == 1)):
            sm, ym, pm = s[mask], ylab[mask], Pi[mask]
            pooled = auc(sm, ym.astype(int))
            per = {}
            for q in np.unique(pm):
                sel = pm == q
                if ym[sel].any() and (~ym[sel]).any():
                    per[q] = auc(sm[sel], ym[sel].astype(int))
            PERP[(key, label)] = per
            per_ids = np.array(sorted(per))
            per_vals = np.array([per[q] for q in per_ids])
            bs_mean = []
            pos = {q: k for k, q in enumerate(per_ids)}
            for bidx in boots:
                take = [pos[q] for q in bidx if q in pos]
                if take:
                    bs_mean.append(per_vals[take].mean())
            out[label] = dict(pooled_auc=rd(pooled), mean_per_problem_auc=rd(per_vals.mean()),
                              mean_per_problem_auc_ci95=[rd(np.quantile(bs_mean, .025)), rd(np.quantile(bs_mean, .975))],
                              problems=len(per_vals),
                              mean_sim_same=rd(sm[ym].mean()), mean_sim_different=rd(sm[~ym].mean()))
        res["measures"][f"{num[key]} {key}"] = out
        P.log(src, key, json.dumps(out))
    # paired differences of the mean per-problem AUC (same problems, same bootstrap resamples)
    res["paired_differences"] = {}
    for label in ("strict", "loose"):
        for a, b in (("tuned|anon_stripped", "base|anon_stripped"), ("tuned|anon_stripped", "tfidf|anon_stripped"),
                     ("tuned|anon_stripped", "tuned|anon")):
            pa, pb = PERP[(a, label)], PERP[(b, label)]
            qs = sorted(set(pa) & set(pb))
            dv = np.array([pa[q] - pb[q] for q in qs])
            pos = {q: k for k, q in enumerate(qs)}
            bs = []
            for bidx in boots:
                take = [pos[q] for q in bidx if q in pos]
                if take:
                    bs.append(dv[take].mean())
            res["paired_differences"][f"{label}: {num[a]} minus {num[b]}"] = dict(
                mean_difference=rd(dv.mean()), ci95=[rd(np.quantile(bs, .025)), rd(np.quantile(bs, .975))],
                problems=len(qs), problems_positive=int((dv > 0).sum()))
    res["note"] = ("Within-problem pairs only. strict: identical paradigm+technique sets vs no shared paradigm and no "
                   "shared technique; loose: identical vs not identical. Problem bootstrap of the mean per-problem AUC; "
                   "paired differences use the same problems and resamples for both measures.")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{src}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    stage, src = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "divalgo"
    {"prepare": prepare, "score": score, "sample": lambda s: sample_codenet(), "agree": lambda s: agree()}[stage](src)
