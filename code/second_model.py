"""second embedding model: does the convergence gap hold with Qwen2.5-Coder and with centring?

Same 994 solutions and the same three views as code/style_check.py (raw, nocomment, anon).
Embeddings:
  * qwen_mid   Qwen2.5-Coder-1.5B, mean-pooled hidden state of the middle layer (14 of 28)
  * qwen_last  same model, last layer
  * unixcoder  as in the pilot
Each embedding set is scored uncentred, after pooled centring (mean of all 994; biased, because
the corpus offset becomes a shared direction) and after own centring (each corpus x language
centred on its own mean; conservative, it also removes any corpus-wide AI style direction).

Per view x model x centring: same-language mean pairwise cosine and size-matched Vendi, with a
problem-level permutation test. GPU only, idle priority, one CPU thread, GPU capped at 5 GB.
Aggregates only -> results/second_model/.

  python -I code/second_model.py
"""
from __future__ import annotations

import collections
import os
import json
import random
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_pilot as P  # noqa: E402  (idle priority, 1 thread, GPU cap, offline)
import style_check as S  # noqa: E402

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

OUT = P.ROOT / "results" / "second_model"


@torch.no_grad()
def qwen_embed(views_codes, name="Qwen/Qwen2.5-Coder-1.5B", max_len=2048, mid=14):
    path = P.local(name)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16, attn_implementation="sdpa").to(P.DEV).eval()
    out = {}
    for view, codes in views_codes.items():
        m_list, l_list = [], []
        for i, c in enumerate(codes):
            ids = tok(c or " ", return_tensors="pt")["input_ids"][:, :max_len].to(P.DEV)
            hs = model.model(ids, output_hidden_states=True).hidden_states
            m_list.append(hs[mid][0].float().mean(0).cpu())
            l_list.append(hs[-1][0].float().mean(0).cpu())
            if i % 500 == 0:
                P.log("qwen", view, i, "/", len(codes))
        out[(view, "qwen_mid")] = torch.stack(m_list)
        out[(view, "qwen_last")] = torch.stack(l_list)
    del model
    torch.cuda.empty_cache()
    return out


def score(E, items, groups, pck_sizes, centre):
    if centre == "pooled":  # biased: the corpus offset becomes a shared direction (kept for transparency)
        E = E - E.mean(0, keepdim=True)
    elif centre == "own":  # conservative: each corpus x language centred on its own mean
        E = E.clone()
        cells = collections.defaultdict(list)
        for i, (src, _, lang, _) in enumerate(items):
            cells[(src, lang)].append(i)
        for idx in cells.values():
            E[idx] = E[idx] - E[idx].mean(0, keepdim=True)
    E = torch.nn.functional.normalize(E.float(), dim=1)
    cos_pck, cos_cn, v_pck = [], [], []
    for (src, p), idx in groups.items():
        langs = [items[i][2] for i in idx]
        Eg = E[idx]
        cos = [float(Eg[a] @ Eg[b]) for a in range(len(idx)) for b in range(a + 1, len(idx)) if langs[a] == langs[b]]
        if src == "PCK2026_AI":
            cos_pck.append(st.mean(cos))
            v_pck.append(P.vendi(Eg) / len(idx))
        else:
            cos_cn.append(st.mean(cos))
    rng = random.Random(P.SEED)
    cn = [idx for k, idx in groups.items() if k[0] != "PCK2026_AI"]
    matched = []
    for _ in range(200):
        vals = []
        for idx in cn:
            m = rng.choice(pck_sizes)
            vals.append(P.vendi(E[rng.sample(idx, m)]) / m)
        matched.append(st.median(vals))
    d, p = S.perm_p(cos_pck, cos_cn)
    vp = st.median(v_pck)
    return dict(cos_pck=round(st.median(cos_pck), 4), cos_codenet=round(st.median(cos_cn), 4), cos_diff=d,
                cos_perm_p=p, pck_above_codenet_max=sum(x > max(cos_cn) for x in cos_pck),
                vendi_pck=round(vp, 4), vendi_codenet_matched=round(st.median(matched), 4),
                vendi_share_draws_at_or_below_pck=round(sum(m <= vp for m in matched) / len(matched), 4))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items = P.load()
    wl = S.whitelists(items)
    views = {"raw": [c for *_, c in items],
             "nocomment": [S.nocomment(c) for *_, c in items],
             "anon": [S.make_anon(wl[lang])(c) for _, _, lang, c in items]}
    groups = collections.defaultdict(list)
    for i, (src, p, *_) in enumerate(items):
        groups[(src, p)].append(i)
    pck_sizes = [len(v) for (s, _), v in groups.items() if s == "PCK2026_AI"]
    cache = Path(os.environ.get("SC_EMB_CACHE", "")) if os.environ.get("SC_EMB_CACHE") else None
    if cache and cache.exists():  # embeddings of participant code stay outside the repository
        embs = torch.load(cache)
    else:
        embs = qwen_embed(views)
        for v, codes in views.items():
            embs[(v, "unixcoder")] = P.unixcoder(codes)
        if cache:
            torch.save(embs, cache)
    res = []
    for (view, model), E in sorted(embs.items()):
        for centre in ("none", "pooled", "own"):
            r = dict(view=view, model=model, centred=centre, **score(E, items, groups, pck_sizes, centre))
            res.append(r)
            P.log(json.dumps(r))
    (OUT / "summary.json").write_text(json.dumps(dict(results=res, note=(
        "Same-language mean pairwise cosine per problem (median over 13 PCK / 37 CodeNet problems); "
        "permutation over problems, 20,000 shuffles; Vendi per solver with CodeNet resampled to PCK group "
        "sizes (200 draws); vendi_share_draws_at_or_below_pck = share of draws as low as PCK. Aggregates only.")),
        indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
