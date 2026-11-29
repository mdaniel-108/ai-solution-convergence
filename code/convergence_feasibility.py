"""feasibility: do AI-assisted solutions converge more than pre-AI human solutions?

Compares between-participant similarity of first accepted solutions:
  * PCK 2026 (AI-assisted, 21 participants, judge problems 795-807), and
  * Project CodeNet AOJ problems of PCK origin (2009-2020, before AI coding assistants),
    with groups of the same size drawn at random.

Similarity: difflib ratio on token sequences (comments stripped), same-language pairs only.
Similarity depends on solution length, so problems are compared within length bands
(median accepted-solution length in tokens).

Feasibility also checks RQ2: pairs of 2026 participants whose dominant provider on the
problem was the same vs different.

Writes aggregates only (per problem and per band; no participant or user identifiers) to
results/.

Run locally:
  python -I code/convergence_feasibility.py
"""
from __future__ import annotations

import collections
import csv
import difflib
import json
import random
import re
import sqlite3
import statistics as st
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JUDGE = ROOT / "datasets" / "pck2026_oln2026"
ZIP = Path(os.environ.get("SC_FIELD_ZIP", "private/field_data.zip"))
CN = Path(os.environ.get("SC_CODENET", "Project_CodeNet"))
CN_PCK = Path(os.environ.get("SC_CODENET_PCK", "work/codenet_pck_origin"))
OUT = ROOT / "results"
LANGS = {"C++": "C++", "C": "C", "Java": "Java"}
GROUP = 21
SEED = 2026
MAX_TOK = 3000
PCK_ORIGIN_RE = re.compile(r"パソコン甲子園|PC Koshien|PCK", re.I)
TOK_RE = re.compile(r"[A-Za-z_]\w*|\d+|\S")
COMMENT_RE = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)


def toks(code: str) -> list[str]:
    code = COMMENT_RE.sub("", code)
    code = "\n".join(l for l in code.splitlines() if not l.lstrip().startswith("#include"))
    return TOK_RE.findall(code)[:MAX_TOK]


def sim(a, b) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def pair_stats(items):
    """items: list of (lang, tokens, tag). Returns similarities of same-language pairs."""
    out = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if items[i][0] == items[j][0]:
                out.append((sim(items[i][1], items[j][1]), items[i][2], items[j][2]))
    return out


def summarise(sims):
    v = [s for s, *_ in sims]
    if not v:
        return dict(pairs=0, median=None, share_ge_08=None)
    return dict(pairs=len(v), median=round(st.median(v), 3), share_ge_08=round(sum(x >= 0.8 for x in v) / len(v), 3))


def band(n):
    return "<150" if n < 150 else "150-299" if n < 300 else ">=300"


# ---------------------------------------------------------------- PCK 2026
def pck2026():
    rows = list(csv.DictReader(open(JUDGE / "submissions.csv", encoding="utf-8-sig")))
    first = {}
    for r in sorted(rows, key=lambda r: r["submitted_at"]):
        k = (r["user_id"], r["problem_id"])
        if r["verdict"] == "AC" and k not in first and r["language"] in LANGS:
            first[k] = r
    # dominant provider per participant x problem (RQ2 feasibility)
    with zipfile.ZipFile(ZIP) as z:
        ar = [json.loads(l) for l in z.read("data/ledger/2026-11-07/attempt_requests.jsonl").decode().splitlines() if l]
        th = {t["thread_id"]: t["problem_id"] for t in
              (json.loads(l) for l in z.read("data/ledger/2026-11-07/thread_summary.jsonl").decode().splitlines() if l)}
    prov = collections.defaultdict(collections.Counter)
    for a in ar:
        p = th.get(a["thread_id"])
        if a.get("participant") and p:
            prov[(a["participant"], str(794 + int(p[-2:])))][a["provider"]] += 1
    byp = collections.defaultdict(list)
    for (u, p), r in first.items():
        code = (JUDGE / r["code_path"]).read_text(encoding="utf-8", errors="ignore")
        main = prov[(u, p)].most_common(1)[0][0] if prov[(u, p)] else "none"
        byp[p].append((LANGS[r["language"]], toks(code), main))
    res, same, diff = [], [], []
    for p in sorted(byp):
        items = byp[p]
        s = pair_stats(items)
        med_len = st.median(len(t) for _, t, _ in items)
        res.append(dict(source="PCK2026_AI", problem=p, solvers=len(items), median_tokens=med_len,
                        band=band(med_len), **summarise(s)))
        for v, a, b in s:
            if "none" in (a, b):
                continue
            (same if a == b else diff).append((v, p))
    return res, same, diff


# ---------------------------------------------------------------- CodeNet baseline
def codenet():
    meta = list(csv.DictReader(open(CN_PCK / "full.csv", encoding="utf-8")))
    probs = sorted({m["problem_id"] for m in meta})
    origin = []
    for p in probs:
        f = CN / "problem_descriptions" / f"{p}.html"
        if f.exists() and PCK_ORIGIN_RE.search(f.read_text(encoding="utf-8", errors="replace")):
            origin.append(p)
    origin = set(origin)
    tried = collections.defaultdict(set)
    first = {}
    for m in sorted((m for m in meta if m["problem_id"] in origin), key=lambda m: int(m["date"])):
        tried[m["problem_id"]].add(m["user_id"])
        k = (m["user_id"], m["problem_id"])
        if m["status"] == "Accepted" and k not in first and m["language"] in LANGS:
            first[k] = m
    byp = collections.defaultdict(list)
    for (u, p), m in first.items():
        byp[p].append(m)
    rng = random.Random(SEED)
    db = sqlite3.connect(CN_PCK / "aoj_code.sqlite")
    res = []
    for p in sorted(byp):
        ms = byp[p]
        if len(ms) < GROUP:
            continue
        pick = rng.sample(ms, GROUP)
        items = []
        for m in pick:
            row = db.execute("select code from code where submission_id=?", (m["submission_id"],)).fetchone()
            if row:
                items.append((LANGS[m["language"]], toks(row[0]), ""))
        if len(items) < GROUP:
            continue
        s = pair_stats(items)
        med_len = st.median(len(t) for _, t, _ in items)
        res.append(dict(source="CodeNet_PCK_origin_preAI", problem=p, solvers=len(items),
                        median_tokens=med_len, band=band(med_len),
                        solve_share=round(len(ms) / len(tried[p]), 3), **summarise(s)))
    return res, len(origin)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pck, same, diff = pck2026()
    cn, n_origin = codenet()
    rows = pck + cn
    keys = sorted({k for r in rows for k in r})
    with open(OUT / "per_problem.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    bands = []
    for src in ("PCK2026_AI", "CodeNet_PCK_origin_preAI"):
        for b in ("<150", "150-299", ">=300"):
            R = [r for r in rows if r["source"] == src and r["band"] == b and r["median"] is not None]
            if R:
                bands.append(dict(source=src, band=b, problems=len(R),
                                  median_of_problem_medians=round(st.median(r["median"] for r in R), 3),
                                  median_share_ge_08=round(st.median(r["share_ge_08"] for r in R), 3)))
    summary = dict(
        codenet_pck_origin_problems=n_origin,
        codenet_problems_with_21_plus_solvers=len(cn),
        pck2026_problems=len(pck),
        bands=bands,
        rq2_same_provider_pairs=summarise([(v,) for v, _ in same]),
        rq2_different_provider_pairs=summarise([(v,) for v, _ in diff]),
        note="Similarity = difflib ratio on tokens, same-language pairs. Aggregates only.",
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
