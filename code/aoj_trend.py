"""does similarity on AOJ challenge problems rise with time since ChatGPT? (full, uncapped download)

Extends the planned year-since-cut analysis (plan section 6.5, capped sample of 25 per side) to every public
accepted C/C++ first solution of the 376 challenge problems (before side from 2020-08-21, the day after
Project CodeNet ends; after side 2022-11-30 to 2026-11-28).

  embed (GPU):  SC_FT_WORK=... python -I code/aoj_trend.py embed
                -> <SC_WORK>/challenge_full/emb_tuned_stripped.npy and units.jsonl (no code, no user names)
  trend (CPU):  python -I code/aoj_trend.py trend
                -> results/aoj_trend/summary.json, per_period.csv (aggregates only)

Measure: #1 (fine-tuned UniXcoder, template-stripped, uncentred), the validated primary measure.
Periods: after side by year since the cut (Y1 to Y4) and by half-year (H1 to H8); placebo: the before side's
last four half-years (2020-11-30 to 2022-11-29), where no AI effect is possible.
Per problem and period: mean pairwise cosine of N_PER solutions drawn at random (REPS draws, averaged),
minus the same quantity for the whole before side. Per problem slope of the period values on the period
index (OLS); median slope over problems with a sign-flip test and a bootstrap CI; the after slope is
compared with the placebo slope on the same problems (paired sign-flip test).
"""
from __future__ import annotations

import collections
import csv
import json
import os
import random
import statistics as st
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("SC_WORK", "work/aoj_analysis"))
OUT = ROOT / "results/aoj_trend"
TAG = "challenge_full"
CUT_MS = datetime(2022, 11, 30, tzinfo=timezone.utc).timestamp() * 1000
DAY_MS = 86400000
N_PER, REPS, SEED, MIN_TOK = 10, 20, 2026, 20


def embed():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import aoj_analysis as A  # noqa: E402
    import finetune as F  # noqa: E402
    from transformers import AutoModel, AutoTokenizer  # noqa: E402
    units = {str(k): v for k, v in A.load_aoj(TAG).items()}
    w = WORK / TAG
    if not (w / "manifest.json").exists():
        prepare(units)
    man = json.loads((w / "manifest.json").read_text(encoding="utf-8"))
    an, ap = A.views(man, w)
    prune = {}
    with open(w / "pruned" / "prune.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            prune[r["id"]] = r
    keep = [m for m in man if prune[m["id"]]["ok"] and len(an[m["id"]].split()) >= MIN_TOK]
    tok = AutoTokenizer.from_pretrained(A.FT_WORK / "tuned")
    model = AutoModel.from_pretrained(A.FT_WORK / "tuned")
    E = F.embed(model, tok, [ap[m["id"]] for m in keep])
    np.save(w / "emb_tuned_stripped.npy", E.numpy().astype(np.float16))
    with open(w / "units.jsonl", "w", encoding="utf-8") as fh:
        for m in keep:
            u = units[m["uid"]]
            fh.write(json.dumps(dict(problem=u["problem"], side=u["side"], date_ms=u["date_ms"],
                                     ntok=len(ap[m["id"]].split()))) + "\n")
    print("embedded", len(keep), "of", len(man), "units", flush=True)


def prepare(units):
    """as aoj_analysis.prepare, but only template stripping (no Dolos pairs: groups of hundreds of
    solutions would give tens of millions of pairs, and the trend uses measure #1 only)"""
    import subprocess
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import finetune as F  # noqa: E402
    import style_check as S  # noqa: E402
    w = WORK / TAG
    (w / "in").mkdir(parents=True, exist_ok=True)
    man = []
    for i, u in enumerate(sorted(units, key=str)):
        x = units[u]
        f = w / "in" / f"{i}.{x['lang']}"
        f.write_text(F.NONASCII.sub("?", S.nocomment(x["code"])), encoding="utf-8")
        man.append(dict(id=i, uid=str(u), lang=x["lang"], path=str(f).replace("\\", "/"), source="AOJ",
                        group=f"{x['problem']}|{x['side']}"))
    (w / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    subprocess.run(["node", str(Path(__file__).with_name("prune.mjs")), str(w / "manifest.json"), str(w / "pruned")],
                   check=True, creationflags=0x40 if sys.platform == "win32" else 0)


def mean_pair(E, idx):
    X = E[idx]
    G = X @ X.T
    n = len(idx)
    return float((G.sum() - np.trace(G)) / (n * (n - 1)))


def period_of(d, scheme):
    t = (d - CUT_MS) / DAY_MS
    if scheme == "year":
        return f"Y{int(t // 365.25) + 1}" if t >= 0 else None
    if scheme == "half":
        return f"H{int(t // 182.625) + 1}" if t >= 0 else None
    if scheme == "placebo_half":  # the before side's last four half-years
        k = int(-t // 182.625)  # 0 = the half-year just before the cut
        return f"P{4 - k}" if t < 0 and k < 4 else None
    raise ValueError(scheme)


def signflip(d, reps=20000, seed=1):
    rng = np.random.default_rng(seed)
    d = np.asarray(d)
    obs = abs(np.median(d))
    null = np.abs(np.median(d * rng.choice([-1, 1], size=(reps, len(d))), axis=1))
    return round(float((1 + (null >= obs).sum()) / (1 + reps)), 5)


def boot(d, reps=5000, seed=1):
    rng = np.random.default_rng(seed)
    d = np.asarray(d)
    m = np.median(d[rng.integers(0, len(d), size=(reps, len(d)))], axis=1)
    return [round(float(np.quantile(m, 0.025)), 5), round(float(np.quantile(m, 0.975)), 5)]


def summarise(d):
    return dict(problems=len(d), median=round(float(np.median(d)), 5), ci95=boot(d), signflip_p=signflip(d),
                above_zero=int(sum(x > 0 for x in d)), below_zero=int(sum(x < 0 for x in d)))


def trend():
    w = WORK / TAG
    E = np.load(w / "emb_tuned_stripped.npy").astype(np.float32)
    U = [json.loads(l) for l in open(w / "units.jsonl", encoding="utf-8")]
    rng = random.Random(SEED)
    by_p = collections.defaultdict(list)
    for k, u in enumerate(U):
        by_p[u["problem"]].append(k)

    def sim(idx):
        if len(idx) < N_PER:
            return None
        return st.mean(mean_pair(E, sorted(rng.sample(idx, N_PER))) for _ in range(REPS))

    res, rows = {}, []
    for scheme, order in (("year", [f"Y{i}" for i in range(1, 5)]), ("half", [f"H{i}" for i in range(1, 9)]),
                          ("placebo_half", [f"P{i}" for i in range(1, 5)])):
        per_period = collections.defaultdict(dict)
        slopes = {}
        for p in sorted(by_p):
            before = [k for k in by_p[p] if U[k]["side"] == "before"]
            sb = sim(before)
            if sb is None:
                continue
            groups = collections.defaultdict(list)
            for k in by_p[p]:
                g = period_of(U[k]["date_ms"], scheme)
                if g:
                    groups[g].append(k)
            vals = {g: sim(groups[g]) for g in order}
            vals = {g: v - sb for g, v in vals.items() if v is not None}
            for g, v in vals.items():
                per_period[g][p] = v
            if len(vals) >= 3:
                x = np.array([order.index(g) for g in vals], float)
                y = np.array(list(vals.values()))
                slopes[p] = float(np.polyfit(x, y, 1)[0])
        res[scheme] = dict(per_period={g: summarise(list(per_period[g].values())) for g in order if per_period[g]},
                           slope=summarise(list(slopes.values())) if slopes else None, slopes=slopes)
        for g in order:
            if per_period[g]:
                s = res[scheme]["per_period"][g]
                rows.append(dict(scheme=scheme, period=g, problems=s["problems"], median_minus_before=s["median"],
                                 ci_low=s["ci95"][0], ci_high=s["ci95"][1], above=s["above_zero"], below=s["below_zero"]))
    common = sorted(set(res["half"]["slopes"]) & set(res["placebo_half"]["slopes"]))
    diff = [res["half"]["slopes"][p] - res["placebo_half"]["slopes"][p] for p in common]
    out = dict(
        measure="#1 fine-tuned UniXcoder, template-stripped, uncentred",
        units=dict(total=len(U), before=sum(u["side"] == "before" for u in U), after=sum(u["side"] == "after" for u in U),
                   problems=len(by_p)),
        n_per_period=N_PER, draws=REPS,
        year=dict(per_period=res["year"]["per_period"], slope_per_year=res["year"]["slope"]),
        half=dict(per_period=res["half"]["per_period"], slope_per_half_year=res["half"]["slope"]),
        placebo_half=dict(per_period=res["placebo_half"]["per_period"], slope_per_half_year=res["placebo_half"]["slope"]),
        after_minus_placebo_slope=summarise(diff) if diff else None,
        note=("Period value = mean pairwise cosine of 10 random solutions in the period (20 draws averaged) minus the "
              "same for the whole before side, per problem. Slopes are OLS on the period index. Aggregates only."))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    with open(OUT / "per_period.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(json.dumps({k: out[k] for k in ("units", "year", "after_minus_placebo_slope")}, indent=1))


def prepare_only():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import aoj_analysis as A  # noqa: E402
    prepare({str(k): v for k, v in A.load_aoj(TAG).items()})


if __name__ == "__main__":
    {"embed": embed, "trend": trend, "prepare": lambda: prepare_only()}[sys.argv[1]]()
