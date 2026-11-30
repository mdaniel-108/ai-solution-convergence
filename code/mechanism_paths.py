"""Where in the session does the similarity arise? Mechanism decomposition and trajectories.

Primary measure #1 (fine-tuned UniXcoder, anonymised + template-stripped; same-language pairs; per problem the mean
pairwise cosine over a set with at most one program per participant). Comparisons are paired over problems
(median difference, sign-flip p, problem bootstrap CI), always with the same participants on both sides:
  (A) trajectory of submissions: similarity at attempt k (k = 1..5; participants with >= k attempts on the problem);
      first submission vs first accepted submission (units whose first submission was rejected);
  (B) judge selection: last rejected submission before acceptance vs the accepted submission;
  (C) repeated prompting: first AI code answer vs the answer in hand (last before the first accepted submission);
  (D) correctness selection among answers: oracle-correct vs oracle-incorrect answers (frozen oracle v2 scores of
      the logged answers after failures, from the companion study's private files), last of each kind per unit;
  (E) editing: cosine between each participant's answer in hand and their own accepted submission; similarity of
      accepted submissions vs answers in hand, split by near-verbatim (cos >= 0.98) and edited units.
Inputs are local and private (session records, judge export, oracle scores of answers and submissions); nothing is executed.
Code and embeddings stay in the work directory; aggregates only ->
results/mechanism_paths/summary.json

  SC_FT_WORK=... SC_WORK=... python -I code/mechanism_paths.py
"""
from __future__ import annotations

import collections
import csv
import json
import os
import pickle
import random
import statistics as st
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_pilot as P  # noqa: E402  (idle priority, 1 thread, GPU cap, offline)
import finetune as F  # noqa: E402
import mechanism as M  # noqa: E402
import style_check as S  # noqa: E402
import field_validated as V  # noqa: E402

import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

FT_WORK = Path(os.environ["SC_FT_WORK"])
WORK = Path(os.environ.get("SC_WORK", "work/mechanism_paths"))
OUT = P.ROOT / "results" / "mechanism_paths"
ORACLE_ANSWERS = Path(os.environ.get("SC_ORACLE_ANSWERS", "private/oracle_answers"))
FROZEN = Path(os.environ.get("SC_ORACLE_SUBMISSIONS", "private/oracle_submission_scores.csv"))
EXT = {"C": "c", "C++": "cpp", "Java": "java"}
KINDS = ("sample", "random", "edge", "large")


def rd(x, k=4):
    return None if x is None else round(float(x), k)


def passes_all(r):
    return int(r["compiles"]) == 1 and all(int(r[f"{k}_passed"]) == int(r[f"{k}_n"]) for k in KINDS)


# ------------------------------------------------------------------ items
def collect():
    subs = list(csv.DictReader(open(P.JUDGE / "submissions.csv", encoding="utf-8-sig")))
    fz = {r["submission_id"]: r for r in csv.DictReader(open(FROZEN, encoding="utf-8"))}
    items = []  # dict(role, user, problem, lang, code, ...)
    by_unit = collections.defaultdict(list)
    for r in subs:
        if r["language"] not in EXT:
            continue
        by_unit[(r["user_id"], r["problem_id"])].append(r)
    first_ac = {}
    for k, rs in by_unit.items():
        rs.sort(key=lambda r: r["submitted_at"])
        for n, r in enumerate(rs, 1):
            code = (P.JUDGE / r["code_path"]).read_text(encoding="utf-8", errors="ignore")
            items.append(dict(role="SUB", user=k[0], problem=k[1], lang=r["language"], code=code, attempt=n,
                              ac=r["verdict"] == "AC", t=r["submitted_at"],
                              oracle=passes_all(fz[r["submission_id"]]) if r["submission_id"] in fz else None))
            if r["verdict"] == "AC" and k not in first_ac:
                first_ac[k] = (n, r)
    # AI answers from the logged calls
    answers = collections.defaultdict(list)
    with zipfile.ZipFile(M.ZIP) as z, z.open("data/analysis/proxy_calls.jsonl") as f:
        for line in f:
            d = json.loads(line)
            if d.get("status") != "success" or not d.get("problem_id") or not d.get("participant"):
                continue
            prob = str(794 + int(d["problem_id"][-2:]))
            t = datetime.fromisoformat(d["created_at"])
            for lang, code in M.answer_blocks(d["response"]):
                answers[(d["participant"], prob)].append((t, lang, code))
    for k, (n, r) in first_ac.items():
        t_ac = datetime.fromisoformat(r["submitted_at"])
        cand = sorted((a for a in answers.get(k, []) if a[0] <= t_ac and M.family(a[1]) == M.family(r["language"])),
                      key=lambda a: a[0])
        if cand:
            items.append(dict(role="ANS_FIRST", user=k[0], problem=k[1], lang=cand[0][1], code=cand[0][2]))
            items.append(dict(role="ANS_HAND", user=k[0], problem=k[1], lang=cand[-1][1], code=cand[-1][2]))
    # oracle-scored answers after failures
    A = pickle.load(open(ORACLE_ANSWERS / "answers.pkl", "rb"))
    sc = {r["key"]: r for r in csv.DictReader(open(ORACLE_ANSWERS / "answers_scores.csv", encoding="utf-8"))}
    probs_sub = {it["problem"] for it in items}
    for a in A:
        if a["scorable"] and a["rid"] in sc and a.get("program") and a.get("lang") in EXT:
            p = str(794 + int(a["problem"]))
            items.append(dict(role="ANS_SCORED", user=a["user"], problem=p, lang=a["lang"], code=a["program"],
                              t=a["t"].isoformat(), correct=passes_all(sc[a["rid"]])))
    assert {it["problem"] for it in items if it["role"] == "ANS_SCORED"} <= probs_sub, "problem ids do not match"
    return items, first_ac


def prepare(items):
    (WORK / "in").mkdir(parents=True, exist_ok=True)
    man = []
    for i, it in enumerate(items):
        f = WORK / "in" / f"{i}.{EXT[it['lang']]}"
        f.write_text(F.NONASCII.sub("?", S.nocomment(it["code"])), encoding="utf-8")
        m = {k: v for k, v in it.items() if k != "code"}
        m.update(id=i, lang=EXT[it["lang"]], path=str(f).replace("\\", "/"))
        man.append(m)
    (WORK / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    subprocess.run(["node", str(Path(__file__).with_name("prune.mjs")), str(WORK / "manifest.json"), str(WORK / "pruned")],
                   check=True, creationflags=0x40 if sys.platform == "win32" else 0)
    return man


# ------------------------------------------------------------------ statistics
def set_sim(E, idx, man):
    v = [float(E[a] @ E[b]) for x, a in enumerate(idx) for b in idx[x + 1:] if man[a]["lang"] == man[b]["lang"]]
    return st.mean(v) if v else None


def signflip(d, reps=20000, seed=1):
    rng = random.Random(seed)
    obs = abs(st.median(d))
    hit = sum(abs(st.median([x if rng.random() < .5 else -x for x in d])) >= obs - 1e-12 for _ in range(reps))
    return (1 + hit) / (1 + reps)


def signflip_exact(d):
    """exact two-sided sign-flip p-value of the median: all 2^n sign assignments (n <= 20)"""
    import itertools
    obs = abs(st.median(d))
    hit = tot = 0
    for s in itertools.product((1, -1), repeat=len(d)):
        tot += 1
        hit += abs(st.median([a * x for a, x in zip(s, d)])) >= obs - 1e-12
    return hit / tot


def tokens(code):
    import re
    return re.findall(r"[A-Za-z_]\w*|\d+|\S", code)


def boot(d, seed=2):
    rng = random.Random(seed)
    b = sorted(st.median(rng.choices(d, k=len(d))) for _ in range(5000))
    return [rd(b[124]), rd(b[4874])]


def paired(E, man, pick_a, pick_b, label_a, label_b):
    """pick_x: dict (user, problem) -> item index. Same participants on both sides, per problem."""
    per = {}
    for p in sorted({k[1] for k in pick_a} & {k[1] for k in pick_b}):
        users = sorted({u for (u, q) in pick_a if q == p} & {u for (u, q) in pick_b if q == p})
        if len(users) < 3:
            continue
        sa = set_sim(E, [pick_a[(u, p)] for u in users], man)
        sb = set_sim(E, [pick_b[(u, p)] for u in users], man)
        if sa is not None and sb is not None:
            per[p] = (sa, sb, len(users))
    if len(per) < 3:
        return dict(problems=len(per), note="too few problems")
    d = [b - a for a, b, _ in per.values()]
    return {f"median_{label_a}": rd(st.median(a for a, _, _ in per.values())),
            f"median_{label_b}": rd(st.median(b for _, b, _ in per.values())),
            f"median_{label_b}_minus_{label_a}": rd(st.median(d)), "ci95": boot(d), "signflip_p": rd(signflip(d), 4),
            "signflip_p_exact": rd(signflip_exact(d), 5),
            f"problems_{label_b}_higher": sum(x > 1e-9 for x in d), f"problems_{label_b}_lower": sum(x < -1e-9 for x in d),
            "problems_exact_zero": sum(abs(x) <= 1e-9 for x in d), "problems": len(per),
            "per_problem_differences_sorted": [round(x, 6) for x in sorted(d)],
            "participants_per_problem_median": st.median(n for *_, n in per.values())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items, first_ac = collect()
    man = prepare(items)
    V.WORK = WORK
    an, ap = V.views(man)
    tok = AutoTokenizer.from_pretrained(FT_WORK / "tuned")
    model = AutoModel.from_pretrained(FT_WORK / "tuned")
    E = torch.nn.functional.normalize(F.embed(model, tok, [ap[m["id"]] for m in man]).float(), dim=1)
    res = dict(counts=dict(collections.Counter(m["role"] for m in man)))
    subs = [k for k, m in enumerate(man) if m["role"] == "SUB"]
    unit = collections.defaultdict(list)
    for k in subs:
        unit[(man[k]["user"], man[k]["problem"])].append(k)
    for k in unit:
        unit[k].sort(key=lambda i: man[i]["attempt"])
    acc = {k: next(i for i in v if man[i]["ac"]) for k, v in unit.items() if any(man[i]["ac"] for i in v)}
    # (A) attempt curve
    curve = {}
    for kk in range(1, 6):
        pick = {k: v[kk - 1] for k, v in unit.items() if len(v) >= kk}
        vals = []
        for p in sorted({q for _, q in pick}):
            idx = [i for (u, q), i in pick.items() if q == p]
            if len(idx) >= 3:
                s = set_sim(E, idx, man)
                if s is not None:
                    vals.append(s)
        curve[str(kk)] = dict(problems=len(vals), median=rd(st.median(vals)) if vals else None,
                              units=len(pick))
    res["A_attempt_curve"] = curve
    first_rej = {k: v[0] for k, v in unit.items() if k in acc and v[0] != acc[k]}
    res["A_first_rejected_vs_accepted"] = paired(E, man, first_rej, {k: acc[k] for k in first_rej}, "first", "accepted")
    # (B) last rejected before acceptance vs accepted
    last_rej = {}
    for k, v in unit.items():
        if k in acc:
            before = [i for i in v if man[i]["attempt"] < man[acc[k]]["attempt"]]
            if before:
                last_rej[k] = before[-1]
    res["B_last_rejected_vs_accepted"] = paired(E, man, last_rej, {k: acc[k] for k in last_rej}, "last_rejected", "accepted")
    # oracle-correct among rejected? descriptive share
    res["B_rejected_oracle_correct_share"] = rd(np.mean([bool(man[i]["oracle"]) for i in last_rej.values()
                                                       if man[i]["oracle"] is not None]), 3)
    # (C) first answer vs answer in hand
    af = {(m["user"], m["problem"]): k for k, m in enumerate(man) if m["role"] == "ANS_FIRST"}
    ah = {(m["user"], m["problem"]): k for k, m in enumerate(man) if m["role"] == "ANS_HAND"}
    res["C_first_answer_vs_answer_in_hand"] = paired(E, man, af, ah, "first_answer", "answer_in_hand")
    res["C_units_first_equals_last"] = sum(float(E[af[k]] @ E[ah[k]]) > 0.999 for k in af if k in ah)
    res["C_units"] = len(af)
    # (D) oracle-correct vs incorrect answers (last of each kind per unit)
    sc = [k for k, m in enumerate(man) if m["role"] == "ANS_SCORED"]
    corr, inc = {}, {}
    for k in sorted(sc, key=lambda i: man[i]["t"]):
        (corr if man[k]["correct"] else inc)[(man[k]["user"], man[k]["problem"])] = k
    res["D_counts"] = dict(scored_answers=len(sc), correct=sum(man[k]["correct"] for k in sc),
                           units_with_correct=len(corr), units_with_incorrect=len(inc))
    res["D_incorrect_vs_correct_answers"] = paired(E, man, inc, corr, "incorrect", "correct")
    res["D_correct_answers_vs_accepted"] = paired(E, man, corr, {k: acc[k] for k in corr if k in acc}, "correct_answer",
                                                  "accepted")
    # (E) editing: own-pair cosine and split
    own = {k: float(E[ah[k]] @ E[acc[k]]) for k in ah if k in acc}
    v = sorted(own.values())
    res["E_answer_in_hand_to_own_submission"] = dict(units=len(v), median=rd(st.median(v)),
                                                     q25=rd(v[len(v) // 4]), q75=rd(v[3 * len(v) // 4]),
                                                     share_ge_098=rd(sum(x >= .98 for x in v) / len(v), 3),
                                                     share_lt_090=rd(sum(x < .90 for x in v) / len(v), 3))
    near = {k for k, x in own.items() if x >= .98}
    for label, keys in (("near_verbatim", near), ("edited", set(own) - near)):
        res[f"E_{label}_answer_vs_accepted"] = paired(E, man, {k: ah[k] for k in keys}, {k: acc[k] for k in keys},
                                                      "answer_in_hand", "accepted")
    # (E') token-level correspondence between the answer in hand and the own accepted submission (comments removed)
    import difflib
    tok_id, ratios = [], []
    for k in own:
        ta = tokens(Path(man[ah[k]]["path"]).read_text(encoding="utf-8"))
        tb = tokens(Path(man[acc[k]]["path"]).read_text(encoding="utf-8"))
        tok_id.append(ta == tb)
        ratios.append(difflib.SequenceMatcher(None, ta, tb, autojunk=False).ratio())
    rs = sorted(ratios)
    res["E_token_level"] = dict(units=len(rs), token_identical=sum(tok_id), token_identical_share=rd(sum(tok_id) / len(rs), 3),
                                ratio_median=rd(st.median(rs)), share_ratio_ge_095=rd(sum(r >= .95 for r in rs) / len(rs), 3),
                                share_ratio_ge_080=rd(sum(r >= .80 for r in rs) / len(rs), 3),
                                cos_ge_098_and_ratio_ge_095=sum(own[k] >= .98 and r >= .95 for k, r in zip(own, ratios)),
                                cos_ge_098=sum(x >= .98 for x in own.values()))
    # Holm over the five process contrasts (exact sign-flip p)
    fam = ["C_first_answer_vs_answer_in_hand", "D_incorrect_vs_correct_answers", "D_correct_answers_vs_accepted",
           "A_first_rejected_vs_accepted", "B_last_rejected_vs_accepted"]
    ps = sorted((res[f]["signflip_p_exact"], f) for f in fam)
    m, run = len(ps), 0.0
    for i, (p, f) in enumerate(ps):
        run = max(run, min(1.0, (m - i) * p))
        res[f]["holm_p_exact"] = rd(run, 5)
    # fixed cohort: the same participant-problem units at attempts 1..K
    for K in (3, 5):
        cohort = {k: v for k, v in unit.items() if len(v) >= K}
        curve_f = {}
        for kk in range(1, K + 1):
            vals = []
            for p in sorted({q for _, q in cohort}):
                idx = [v[kk - 1] for (u, q), v in cohort.items() if q == p]
                if len(idx) >= 3:
                    s = set_sim(E, idx, man)
                    if s is not None:
                        vals.append((p, s))
            curve_f[str(kk)] = dict(problems=len(vals), median=rd(st.median(s for _, s in vals)) if vals else None)
        first_last = paired(E, man, {k: v[0] for k, v in cohort.items()}, {k: v[K - 1] for k, v in cohort.items()},
                            "attempt1", f"attempt{K}")
        res[f"A_fixed_cohort_ge{K}"] = dict(units=len(cohort), curve=curve_f, first_vs_attempt_K=first_last)
    res["note"] = ("Measure #1; per problem, mean same-language pairwise cosine over one program per participant; "
                   "paired over problems with the same participants on both sides (>= 3 per problem). Oracle = frozen "
                   "oracle v2 of the companion study (scores of logged answers after failures and of all submissions).")
    (OUT / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
