"""GPU pilot: embedding diversity and model surprise of accepted solutions.

Same units as code/convergence_feasibility.py: first accepted solution per person and
problem (C, C++, Java); PCK 2026 (AI-assisted) vs CodeNet PCK-origin problems (2009-2020,
pre-AI), 21 solvers drawn per CodeNet problem (seed 2026).

Measures (all on the GPU, local cached models only, no network):
  * UniXcoder embeddings (mean over 512-token windows): mean pairwise cosine similarity of
    same-language pairs, and the Vendi score (effective number of distinct solutions) per
    problem, also normalised by group size.
  * Qwen2.5-Coder-1.5B: mean token surprise (negative log-likelihood, nats/token) per solution.

Runs gently: idle process priority, one CPU thread, GPU memory capped at 5 GB.
Writes aggregates only (per problem, per band) to results/gpu_pilot/.

  python -I code/gpu_pilot.py
"""
from __future__ import annotations

import ctypes
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "TOKENIZERS_PARALLELISM"):
    os.environ[v] = "1" if v != "TOKENIZERS_PARALLELISM" else "false"
if sys.platform == "win32":  # IDLE_PRIORITY_CLASS: never compete with the user's CPU job
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)

import csv
import collections
import json
import random
import sqlite3
import statistics as st
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convergence_feasibility import (CN, GROUP, JUDGE, LANGS, PCK_ORIGIN_RE, SEED, CN_PCK,  # noqa: E402
                                         band)

torch.set_num_threads(1)
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("SC_GPU_FRACTION", 5 / 8)))
DEV = "cuda"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "gpu_pilot"


def local(repo):
    """Snapshot folder of a cached model (no network; tolerates missing README/LICENSE)."""
    base = Path(os.environ["HF_HUB_CACHE"]) / ("models--" + repo.replace("/", "--"))
    return str(base / "snapshots" / (base / "refs" / "main").read_text().strip())


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- data (same units as feasibility)
def load():
    items = []  # (source, problem, lang, code)
    rows = list(csv.DictReader(open(JUDGE / "submissions.csv", encoding="utf-8-sig")))
    first = {}
    for r in sorted(rows, key=lambda r: r["submitted_at"]):
        k = (r["user_id"], r["problem_id"])
        if r["verdict"] == "AC" and k not in first and r["language"] in LANGS:
            first[k] = r
    for (_, p), r in first.items():
        items.append(("PCK2026_AI", p, LANGS[r["language"]],
                      (JUDGE / r["code_path"]).read_text(encoding="utf-8", errors="ignore")))
    meta = list(csv.DictReader(open(CN_PCK / "full.csv", encoding="utf-8")))
    origin = set()
    for p in sorted({m["problem_id"] for m in meta}):
        f = CN / "problem_descriptions" / f"{p}.html"
        if f.exists() and PCK_ORIGIN_RE.search(f.read_text(encoding="utf-8", errors="replace")):
            origin.add(p)
    cfirst = {}
    for m in sorted((m for m in meta if m["problem_id"] in origin), key=lambda m: int(m["date"])):
        k = (m["user_id"], m["problem_id"])
        if m["status"] == "Accepted" and k not in cfirst and m["language"] in LANGS:
            cfirst[k] = m
    byp = collections.defaultdict(list)
    for (_, p), m in cfirst.items():
        byp[p].append(m)
    rng = random.Random(SEED)  # same draw order as the feasibility script
    db = sqlite3.connect(CN_PCK / "aoj_code.sqlite")
    for p in sorted(byp):
        if len(byp[p]) < GROUP:
            continue
        for m in rng.sample(byp[p], GROUP):
            row = db.execute("select code from code where submission_id=?", (m["submission_id"],)).fetchone()
            if row:
                items.append(("CodeNet_PCK_origin_preAI", p, LANGS[m["language"]], row[0]))
    return items


# ---------------------------------------------------------------- models
@torch.no_grad()
def unixcoder(codes):
    tok = AutoTokenizer.from_pretrained(local("microsoft/unixcoder-base"))
    model = AutoModel.from_pretrained(local("microsoft/unixcoder-base")).to(DEV).eval().half()
    embs = []
    for i, c in enumerate(codes):
        ids = tok(c, add_special_tokens=False)["input_ids"] or [tok.unk_token_id]
        vecs, wts = [], []
        for s in range(0, len(ids), 510):
            w = [tok.cls_token_id] + ids[s:s + 510] + [tok.sep_token_id]
            h = model(torch.tensor([w], device=DEV)).last_hidden_state[0, 1:-1].mean(0)
            vecs.append(h.float())
            wts.append(len(w) - 2)
        e = sum(v * n for v, n in zip(vecs, wts)) / sum(wts)
        embs.append(torch.nn.functional.normalize(e, dim=0).cpu())
        if i % 500 == 0:
            log("unixcoder", i, "/", len(codes))
    del model
    torch.cuda.empty_cache()
    return torch.stack(embs)


@torch.no_grad()
def surprise(codes, name="Qwen/Qwen2.5-Coder-1.5B", max_len=2048):
    name = local(name)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, attn_implementation="sdpa").to(DEV).eval()
    out = []
    for i, c in enumerate(codes):
        ids = tok(c, return_tensors="pt")["input_ids"][:, :max_len].to(DEV)
        if ids.shape[1] < 2:
            out.append(float("nan"))
            continue
        h = model.model(ids).last_hidden_state[0]  # logits in chunks: full-vocab logits do not fit
        tgt, nll = ids[0, 1:], 0.0
        for s in range(0, h.shape[0] - 1, 256):
            lg = model.lm_head(h[s:s + 256][: tgt.shape[0] - s]).float()
            nll += float(torch.nn.functional.cross_entropy(lg, tgt[s:s + lg.shape[0]], reduction="sum"))
        out.append(nll / tgt.shape[0])
        if i % 500 == 0:
            log("qwen", i, "/", len(codes))
    del model
    torch.cuda.empty_cache()
    return out


def vendi(E):
    """Vendi score with cosine kernel: exp(entropy of eigenvalues of K/n)."""
    K = (E @ E.T) / len(E)
    ev = torch.linalg.eigvalsh(K.double()).clamp(min=0)
    ev = ev[ev > 1e-12]
    return float(torch.exp(-(ev * ev.log()).sum()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items = load()
    log("solutions", len(items), collections.Counter(s for s, *_ in items))
    codes = [c for *_, c in items]
    E = unixcoder(codes)
    S = surprise(codes)
    groups = collections.defaultdict(list)
    for i, (src, p, lang, _) in enumerate(items):
        groups[(src, p)].append(i)
    rows = []
    for (src, p), idx in sorted(groups.items()):
        Eg = E[idx]
        langs = [items[i][2] for i in idx]
        cos = [float(Eg[a] @ Eg[b]) for a in range(len(idx)) for b in range(a + 1, len(idx)) if langs[a] == langs[b]]
        v = vendi(Eg)
        sp = [S[i] for i in idx if S[i] == S[i]]
        med_len = st.median(len(items[i][3].split()) for i in idx)
        rows.append(dict(source=src, problem=p, solvers=len(idx), same_lang_pairs=len(cos),
                         mean_cos_same_lang=round(st.mean(cos), 4) if cos else None,
                         vendi=round(v, 3), vendi_per_solver=round(v / len(idx), 4),
                         median_surprise_nats=round(st.median(sp), 4) if sp else None,
                         median_ws_tokens=med_len))
    with open(OUT / "per_problem.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # bands from the feasibility output (difflib token length), for comparability
    fb = {r["problem"]: r["band"] for r in csv.DictReader(open(OUT.parent / "per_problem.csv", encoding="utf-8"))}
    summ = []
    for src in ("PCK2026_AI", "CodeNet_PCK_origin_preAI"):
        for b in ("all", "<150", "150-299", ">=300"):
            R = [r for r in rows if r["source"] == src and (b == "all" or fb.get(r["problem"]) == b)]
            if not R:
                continue
            summ.append(dict(source=src, band=b, problems=len(R),
                             median_mean_cos=round(st.median(r["mean_cos_same_lang"] for r in R if r["mean_cos_same_lang"] is not None), 4),
                             median_vendi_per_solver=round(st.median(r["vendi_per_solver"] for r in R), 4),
                             median_surprise=round(st.median(r["median_surprise_nats"] for r in R if r["median_surprise_nats"]), 4)))
    (OUT / "summary.json").write_text(json.dumps(dict(bands=summ, note=(
        "UniXcoder mean-pooled cosine (same-language pairs); Vendi with cosine kernel, divided by "
        "group size (1 = all distinct, 1/n = identical); Qwen2.5-Coder-1.5B mean token NLL. "
        "Aggregates only.")), indent=1), encoding="utf-8")
    log(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
