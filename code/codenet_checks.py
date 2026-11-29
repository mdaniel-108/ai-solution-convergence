"""checks on the full CodeNet AOJ extract (pre-AI, <= 2020-08-20), with the frozen primary measure.

(1) Policy of CodeNet's AOJ code: CodeNet submissions matched to the AOJ accepted-solution listings
    (problem + submission second, +-1 s, unique match) -> share public / private.
(2) Same-problem placebo cuts: the challenge problems of the AOJ before/after study that are in CodeNet;
    fake cuts 2014 / 2016 / 2018, windows of 3 years; each user's first accepted C/C++ solution;
    n = min(n_before, n_after, 25) per side, problems with n >= 15 (as in the analysis plan §3).
    Measure #1: fine-tuned UniXcoder, anonymised + template-stripped, uncentred (and #3, base #5 for contrast).
    Per problem late - early; median, sign-flip test, bootstrap CI.
Code and intermediate files stay in SC_WORK (local work directory); the model is read from SC_TUNED.
Aggregates only -> results/codenet_checks/.

  python -I code/codenet_checks.py
"""
from __future__ import annotations

import collections
import csv
import json
import os
import random
import sqlite3
import statistics as st
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finetune as F  # noqa: E402  (views, embed; idle priority, GPU cap)
import placebo_validation as T  # noqa: E402

import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "codenet_checks"
DB = Path(os.environ.get("SC_CODENET_DB", "work/codenet_aoj_cpp.sqlite"))
AOJ_CACHE = Path(os.environ.get("SC_AOJ_CACHE", "work/aoj_cache")) / "all"
WORK = Path(os.environ.get("SC_WORK", "work/codenet_checks"))
TUNED = Path(os.environ.get("SC_TUNED", "."))
CUTS, CAP, MIN_N, SEED = (2014, 2016, 2018), 25, 15, 2026


def usable():
    rows = csv.DictReader(open(ROOT / "results/aoj_public_all/per_problem.csv", encoding="utf-8"))
    return [r["problem"] for r in rows if r["problem"].isdigit()
            and int(r["before_public_users_cpp"]) >= 21 and int(r["after_public_users_cpp"]) >= 21]


def policy_check(db, probs):
    c = collections.Counter()
    for pid in probs:
        f = AOJ_CACHE / f"{pid}.json"
        if not f.exists():
            continue
        m = collections.defaultdict(list)
        for d, pol, lang, _ in json.loads(f.read_text(encoding="utf-8")):
            m[d // 1000].append(pol)
        for (d,) in db.execute("select date from code where problem_id=?", ("p" + pid.zfill(5),)):
            hit = m.get(d) or m.get(d - 1) or m.get(d + 1)
            c[f"matched_{hit[0]}" if hit and len(hit) == 1 else "unmatched"] += 1
    matched = sum(v for k, v in c.items() if k.startswith("matched"))
    return dict(counts=dict(c), share_public_of_matched=round(c["matched_public"] / matched, 4) if matched else None)


def year(ts):
    return datetime.fromtimestamp(ts, timezone.utc).year


def placebo_units(db, probs):
    rng = random.Random(SEED)
    units = {}
    for pid in probs:
        first = {}
        for sid, user, d in db.execute("select submission_id, user_id, date from code where problem_id=? order by date",
                                       ("p" + pid.zfill(5),)):
            first.setdefault(user, (d, sid))
        for cut in CUTS:
            e = sorted(s for d, s in first.values() if cut - 3 <= year(d) < cut)
            l = sorted(s for d, s in first.values() if cut <= year(d) < cut + 3)
            n = min(len(e), len(l), CAP)
            if n >= MIN_N:
                units[(cut, pid, "early")] = rng.sample(e, n)
                units[(cut, pid, "late")] = rng.sample(l, n)
    return units


def signflip(d, reps=20000, seed=1):
    rng = random.Random(seed)
    obs = abs(st.median(d))
    hits = sum(abs(st.median([x if rng.random() < 0.5 else -x for x in d])) >= obs for _ in range(reps))
    return round((1 + hits) / (1 + reps), 5)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB)
    probs = usable()
    in_cn = [p for p in probs if db.execute("select 1 from code where problem_id=? limit 1", ("p" + p.zfill(5),)).fetchone()]
    pol = policy_check(db, in_cn)
    F.P.log("policy", json.dumps(pol))
    units = placebo_units(db, in_cn)
    sids = sorted({s for v in units.values() for s in v})
    man = []
    (WORK / "in").mkdir(exist_ok=True)
    for i, s in enumerate(sids):
        code, lang = db.execute("select code, language from code where submission_id=?", (s,)).fetchone()
        ext = "c" if lang == "C" else "cpp"
        f = WORK / "in" / f"{i}.{ext}"
        f.write_text(F.NONASCII.sub("?", F.S.nocomment(code)), encoding="utf-8")
        man.append(dict(id=i, lang=ext, path=str(f).replace("\\", "/"), sid=s, source="CodeNet"))
    (WORK / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    F.P.log("placebo units", len(units), "solutions", len(man))
    subprocess.run(["node", str(Path(__file__).with_name("prune.mjs")), str(WORK / "manifest.json"), str(WORK / "pruned")],
                   check=True, creationflags=0x40 if sys.platform == "win32" else 0)
    F.WORK = WORK
    an, ap, _, _ = F.views(man)
    row = {m["sid"]: k for k, m in enumerate(man)}
    lang_of = {m["sid"]: m["lang"] for m in man}
    res = {}
    specs = {"#1 tuned|anon_stripped": ("tuned", ap), "#3 tuned|anon": ("tuned", an), "#5 base|anon_stripped": ("base", ap)}
    models = {"base": F.load_base(), "tuned": (AutoTokenizer.from_pretrained(TUNED), AutoModel.from_pretrained(TUNED))}
    cache = {}
    for name, (mname, texts) in specs.items():
        key = (mname, id(texts))
        if key not in cache:
            tok, model = models[mname]
            cache[key] = F.embed(model, tok, [texts[m["id"]] for m in man])
        E = cache[key]

        def sim(group):
            idx = [row[s] for s in group]
            langs = [lang_of[s] for s in group]
            G = E[idx] @ E[idx].T
            v = [float(G[a, b]) for a in range(len(idx)) for b in range(a + 1, len(idx)) if langs[a] == langs[b]]
            return st.mean(v)
        out = {}
        per = []
        for cut in CUTS:
            d = []
            for (c, p, s), g in units.items():
                if c == cut and s == "early":
                    e, l = sim(g), sim(units[(c, p, "late")])
                    d.append(l - e)
                    per.append(dict(measure=name, cut=cut, problem=p, n=len(g), early=round(e, 4), late=round(l, 4)))
            out[str(cut)] = dict(problems=len(d), median_late_minus_early=round(st.median(d), 4), ci95=T.boot_ci(d),
                                 signflip_p=signflip(d), share_positive=round(sum(x > 0 for x in d) / len(d), 4),
                                 abs_p95=round(sorted(abs(x) for x in d)[int(0.95 * len(d)) - 1], 4))
        res[name] = out
        F.P.log(name, json.dumps(out))
        with open(OUT / f"placebo_per_problem_{name.split()[0][1:]}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(per[0]))
            w.writeheader()
            w.writerows(per)
    (OUT / "summary.json").write_text(json.dumps(dict(
        problems_usable=len(probs), problems_in_codenet=len(in_cn), codenet_policy=pol, placebo_same_problems=res,
        design=dict(cuts=CUTS, window_years=3, cap_per_side=CAP, min_n=MIN_N, unit="first accepted C/C++ per user"),
        note=("Pre-AI CodeNet AOJ only. Policy: CodeNet submissions matched to AOJ listings by problem and second. "
              "Placebo on the AOJ before/after challenge problems; frozen measures from finetune. Aggregates only.")),
        indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
