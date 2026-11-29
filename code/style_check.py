"""style check: does the embedding gap survive when style is removed?

Re-embeds the same 994 solutions as code/gpu_pilot.py under three normalisations:
  raw        the code as submitted (reproduces the pilot)
  nocomment  comments removed, string literals -> "S", blank lines and indentation removed
  anon       nocomment + includes/imports/`using namespace`/fast-I/O boilerplate removed, and every
             identifier renamed v1, v2, ... in order of first use, except language keywords and
             library/API names (identifiers used in >= 5% of the pre-AI CodeNet solutions of that
             language, so the whitelist is not tuned on the AI-assisted code)

For each view: same-language mean pairwise cosine and Vendi per solver per problem, a
problem-level permutation test, and a size-matched Vendi (CodeNet groups resampled to the PCK
group sizes, 200 draws). Aggregates only -> results/style_check/.

  python -I code/style_check.py
"""
from __future__ import annotations

import collections
import csv
import json
import random
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_pilot as P  # noqa: E402  (sets idle priority, 1 thread, GPU cap, offline)

OUT = P.ROOT / "results" / "style_check"
COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)
STRING = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'')
IDENT = re.compile(r"[A-Za-z_]\w*")
BOILER = re.compile(r"^\s*(#\s*include|#\s*define\s+(int|ll|rep|REP|FOR|all)\b|import\s|package\s|using\s+namespace|"
                    r".*sync_with_stdio|.*cin\.tie|.*cout\.tie|#\s*pragma)")
KEYWORDS = set("""alignas alignof and asm auto bool break case catch char class const constexpr continue
decltype default delete do double else enum explicit extern false float for friend goto if inline int long
mutable namespace new noexcept not nullptr operator or private protected public register return short signed
sizeof static static_cast struct switch template this throw true try typedef typename union unsigned using
virtual void volatile while abstract boolean byte extends final finally implements instanceof interface
native null package strictfp super synchronized throws transient var main define include""".split())


def nocomment(code: str) -> str:
    code = COMMENT.sub("", code)
    code = STRING.sub('"S"', code)
    return "\n".join(l.strip() for l in code.splitlines() if l.strip())


def make_anon(whitelist):
    def anon(code: str) -> str:
        lines = [l for l in nocomment(code).splitlines() if not BOILER.match(l)]
        names = {}

        def sub(m):
            w = m.group(0)
            if w in KEYWORDS or w in whitelist:
                return w
            return names.setdefault(w, f"v{len(names) + 1}")
        return "\n".join(IDENT.sub(sub, l) for l in lines)
    return anon


def whitelists(items):
    per = collections.defaultdict(collections.Counter)
    n = collections.Counter()
    for src, _, lang, code in items:
        if src != "PCK2026_AI":
            n[lang] += 1
            per[lang].update(set(IDENT.findall(nocomment(code))))
    return {lang: {w for w, c in per[lang].items() if c >= 0.05 * n[lang]} for lang in per}


def perm_p(a, b, reps=20000, seed=1):
    obs = st.median(a) - st.median(b)
    x, rng, k = a + b, random.Random(seed), 0
    for _ in range(reps):
        rng.shuffle(x)
        k += abs(st.median(x[:len(a)]) - st.median(x[len(a):])) >= abs(obs)
    return round(obs, 4), round(k / reps, 4)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items = P.load()
    wl = whitelists(items)
    P.log("whitelist sizes", {k: len(v) for k, v in wl.items()})
    groups = collections.defaultdict(list)
    for i, (src, p, *_ ) in enumerate(items):
        groups[(src, p)].append(i)
    pck_sizes = [len(v) for (s, _), v in groups.items() if s == "PCK2026_AI"]
    views = {"raw": lambda c: c, "nocomment": nocomment}
    rows, summary = [], []
    for view in ("raw", "nocomment", "anon"):
        f = views.get(view) or None
        codes = [(make_anon(wl[lang]) if view == "anon" else f)(c) for _, _, lang, c in items]
        E = P.unixcoder(codes)
        per = {}
        for (src, p), idx in sorted(groups.items()):
            langs = [items[i][2] for i in idx]
            Eg = E[idx]
            cos = [float(Eg[a] @ Eg[b]) for a in range(len(idx)) for b in range(a + 1, len(idx)) if langs[a] == langs[b]]
            per[(src, p)] = dict(view=view, source=src, problem=p, solvers=len(idx),
                                 mean_cos_same_lang=round(st.mean(cos), 4),
                                 vendi_per_solver=round(P.vendi(Eg) / len(idx), 4))
        rows += per.values()
        # size-matched Vendi: CodeNet groups subsampled to PCK group sizes
        rng = random.Random(P.SEED)
        cn = [(k, idx) for k, idx in groups.items() if k[0] != "PCK2026_AI"]
        matched = []
        for _ in range(200):
            vals = []
            for k, idx in cn:
                m = rng.choice(pck_sizes)
                sub = rng.sample(idx, m)
                vals.append(P.vendi(E[sub]) / m)
            matched.append(st.median(vals))
        a = [r["mean_cos_same_lang"] for r in per.values() if r["source"] == "PCK2026_AI"]
        b = [r["mean_cos_same_lang"] for r in per.values() if r["source"] != "PCK2026_AI"]
        va = [r["vendi_per_solver"] for r in per.values() if r["source"] == "PCK2026_AI"]
        vb = [r["vendi_per_solver"] for r in per.values() if r["source"] != "PCK2026_AI"]
        d_cos, p_cos = perm_p(a, b)
        d_v, p_v = perm_p(va, vb)
        summary.append(dict(view=view,
                            cos_pck_median=round(st.median(a), 4), cos_codenet_median=round(st.median(b), 4),
                            cos_diff=d_cos, cos_perm_p=p_cos, pck_problems_above_codenet_max=sum(x > max(b) for x in a),
                            vendi_pck_median=round(st.median(va), 4), vendi_codenet_median=round(st.median(vb), 4),
                            vendi_diff=d_v, vendi_perm_p=p_v,
                            vendi_codenet_size_matched_median=round(st.median(matched), 4),
                            vendi_codenet_size_matched_range=[round(min(matched), 4), round(max(matched), 4)]))
        P.log(json.dumps(summary[-1]))
    with open(OUT / "per_problem.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "summary.json").write_text(json.dumps(dict(
        views=summary, whitelist_sizes={k: len(v) for k, v in wl.items()},
        note="UniXcoder embeddings; permutation over problems (13 PCK vs 37 CodeNet), 20,000 shuffles. Aggregates only."),
        indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
