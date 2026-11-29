"""robustness and mechanism (GPU; UniXcoder on the anonymised view, as in style_check).

(1) Robustness: the pilot compared PCK 2026 with ONE random draw of 21 CodeNet solvers per
    problem. Here every first accepted CodeNet solution on the 37 PCK-origin problems is embedded
    once, and the comparison is repeated over 200 fresh draws, each CodeNet group drawn at the
    size of a PCK group.
(2) Mechanism: for each PCK 2026 participant and problem with an accepted solution, the "answer in
    hand" is the last AI answer code block (same language family as the accepted solution)
    received before the first accepted submission. Do these AI answers converge across
    participants as much as the submissions do?

Similarity: same-language mean pairwise cosine per problem, uncentred and own-centred (each
corpus x language on its own mean). Aggregates only -> results/mechanism/.

  python -I code/mechanism.py
"""
from __future__ import annotations

import collections
import csv
import json
import random
import re
import sqlite3
import statistics as st
import sys
import zipfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_pilot as P  # noqa: E402  (idle priority, 1 thread, GPU cap, offline)
import style_check as S  # noqa: E402

import torch  # noqa: E402
from convergence_feasibility import CN, LANGS, PCK_ORIGIN_RE, CN_PCK, ZIP  # noqa: E402

OUT = P.ROOT / "results" / "mechanism"
FENCE = re.compile(r"```([A-Za-z+#]*)[^\n]*\n(.*?)```", re.S)
TAG = {"cpp": "C++", "c++": "C++", "cc": "C++", "cxx": "C++", "c": "C", "java": "Java"}


def guess_lang(tag, code):
    t = TAG.get(tag.lower())
    if t:
        return t
    if re.search(r"\bpublic\s+class\b|System\.out", code):
        return "Java"
    if re.search(r"#include|std::|cout|cin\b", code):
        return "C++" if re.search(r"std::|cout|cin\b|<iostream>|bits/stdc", code) else "C"
    return None


def strings(x):
    if isinstance(x, str):
        s = x.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                yield from strings(json.loads(s))
                return
            except ValueError:
                pass
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from strings(v)


def answer_blocks(resp):
    out = []
    for s in strings(resp):
        for tag, code in FENCE.findall(s):
            lang = guess_lang(tag, code)
            if lang and len(code) > 40:
                out.append((lang, code))
        if not FENCE.search(s) and re.search(r"#include|public\s+class", s) and len(s) > 80:
            lang = guess_lang("", s)  # code in a tool-call argument (edit proposal) without a fence
            if lang:
                out.append((lang, s))
    return out


def family(lang):
    return "C/C++" if lang in ("C", "C++") else lang


def pck_units():
    rows = list(csv.DictReader(open(P.JUDGE / "submissions.csv", encoding="utf-8-sig")))
    first = {}
    for r in sorted(rows, key=lambda r: r["submitted_at"]):
        k = (r["user_id"], r["problem_id"])
        if r["verdict"] == "AC" and k not in first and r["language"] in LANGS:
            first[k] = r
    answers = collections.defaultdict(list)
    with zipfile.ZipFile(ZIP) as z, z.open("data/analysis/proxy_calls.jsonl") as f:
        for line in f:
            d = json.loads(line)
            if d.get("status") != "success" or not d.get("problem_id") or not d.get("participant"):
                continue
            prob = str(794 + int(d["problem_id"][-2:]))
            t = datetime.fromisoformat(d["created_at"])
            for lang, code in answer_blocks(d["response"]):
                answers[(d["participant"], prob)].append((t, lang, code))
    subs, ans = [], []
    for (u, p), r in first.items():
        lang = LANGS[r["language"]]
        t_ac = datetime.fromisoformat(r["submitted_at"])
        code = (P.JUDGE / r["code_path"]).read_text(encoding="utf-8", errors="ignore")
        cand = [a for a in answers.get((u, p), []) if a[0] <= t_ac and family(a[1]) == family(lang)]
        subs.append(("PCK2026_submission", p, lang, code, u))
        if cand:
            a = max(cand, key=lambda a: a[0])
            ans.append(("PCK2026_AI_answer", p, lang, a[2], u))
    return subs, ans


def codenet_all():
    meta = list(csv.DictReader(open(CN_PCK / "full.csv", encoding="utf-8")))
    origin = set()
    for p in sorted({m["problem_id"] for m in meta}):
        f = CN / "problem_descriptions" / f"{p}.html"
        if f.exists() and PCK_ORIGIN_RE.search(f.read_text(encoding="utf-8", errors="replace")):
            origin.add(p)
    first = {}
    for m in sorted((m for m in meta if m["problem_id"] in origin), key=lambda m: int(m["date"])):
        k = (m["user_id"], m["problem_id"])
        if m["status"] == "Accepted" and k not in first and m["language"] in LANGS:
            first[k] = m
    db = sqlite3.connect(CN_PCK / "aoj_code.sqlite")
    out = []
    for (u, p), m in first.items():
        row = db.execute("select code from code where submission_id=?", (m["submission_id"],)).fetchone()
        if row:
            out.append(("CodeNet_PCK_origin_preAI", p, LANGS[m["language"]], row[0], u))
    return out


def centre_own(E, items):
    E = E.clone()
    cells = collections.defaultdict(list)
    for i, it in enumerate(items):
        cells[(it[0], it[2])].append(i)
    for idx in cells.values():
        E[idx] = E[idx] - E[idx].mean(0, keepdim=True)
    return torch.nn.functional.normalize(E, dim=1)


def mean_cos(E, items, idx):
    v = [float(E[a] @ E[b]) for x, a in enumerate(idx) for b in idx[x + 1:] if items[a][2] == items[b][2]]
    return st.mean(v) if v else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    subs, ans = pck_units()
    cn = codenet_all()
    items = subs + ans + cn
    P.log("units", collections.Counter(i[0] for i in items))
    wl = S.whitelists([(i[0] if i[0].startswith("CodeNet") else "PCK2026_AI", i[1], i[2], i[3]) for i in items])
    codes = [S.make_anon(wl[i[2]])(i[3]) for i in items]
    E_raw = P.unixcoder(codes)
    res = {}
    for centring in ("none", "own"):
        E = torch.nn.functional.normalize(E_raw, dim=1) if centring == "none" else centre_own(E_raw, items)
        groups = collections.defaultdict(list)
        for i, it in enumerate(items):
            groups[(it[0], it[1])].append(i)
        # (2) mechanism: answers vs submissions, problem by problem
        per = {}
        for p in sorted({it[1] for it in subs}):
            s, a = groups.get(("PCK2026_submission", p), []), groups.get(("PCK2026_AI_answer", p), [])
            users = {items[i][4] for i in a}  # same people on both sides: those with an answer in hand
            s_same = [i for i in s if items[i][4] in users]
            per[p] = dict(submissions=len(s), answers=len(a), sub_cos=mean_cos(E, items, s),
                          sub_cos_same_people=mean_cos(E, items, s_same), ans_cos=mean_cos(E, items, a))
        sc = [v["sub_cos"] for v in per.values() if v["sub_cos"] is not None]
        ac = [v["ans_cos"] for v in per.values() if v["ans_cos"] is not None]
        # (1) robustness: 200 size-matched CodeNet draws
        sizes = [len(groups[("PCK2026_submission", p)]) for p in per]
        rng = random.Random(P.SEED)
        cn_groups = [idx for (src, _), idx in groups.items() if src.startswith("CodeNet")]
        draws, wins = [], 0
        for _ in range(200):
            vals = [mean_cos(E, items, rng.sample(idx, min(len(idx), rng.choice(sizes)))) for idx in cn_groups]
            m = st.median(v for v in vals if v is not None)
            draws.append(m)
            wins += st.median(sc) > m
        res[centring] = dict(
            submissions_median_cos=round(st.median(sc), 4),
            ai_answers_median_cos=round(st.median(ac), 4),
            submissions_same_people_median_cos=round(st.median(
                v["sub_cos_same_people"] for v in per.values() if v["sub_cos_same_people"] is not None), 4),
            answers_minus_submissions_same_people_median=round(st.median(
                v["ans_cos"] - v["sub_cos_same_people"] for v in per.values()
                if v["ans_cos"] is not None and v["sub_cos_same_people"] is not None), 4),
            problems_answers_more_alike=sum(1 for v in per.values() if v["ans_cos"] is not None
                                            and v["sub_cos_same_people"] is not None and v["ans_cos"] > v["sub_cos_same_people"]),
            problems_compared=sum(1 for v in per.values() if v["ans_cos"] is not None and v["sub_cos_same_people"] is not None),
            codenet_draw_median_cos=round(st.median(draws), 4),
            codenet_draw_range=[round(min(draws), 4), round(max(draws), 4)],
            pck_submissions_above_codenet_in_draws=f"{wins}/200",
            per_problem={p: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()} for p, d in per.items()})
        P.log(centring, json.dumps({k: v for k, v in res[centring].items() if k != "per_problem"}))
    (OUT / "summary.json").write_text(json.dumps(dict(
        units={k: n for k, n in collections.Counter(i[0] for i in items).items()},
        participants_with_answer_in_hand=len({i[4] for i in ans}), results=res,
        note=("UniXcoder, anonymised view; same-language mean pairwise cosine per problem; answer in hand = last AI "
              "code block of the same language family before the first accepted submission. Aggregates only.")),
        indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
