"""Correctness of the model-only answers (TOSEM v11; review 2: "the model-only design does not condition on
correctness").

  fetch  (Windows): judge test data and limits of AOJ problems 4096-4108 (the 13 PCK 2026 problems)
                    GET https://judgedat.u-aizu.ac.jp/testcases/{id}/header, .../{serial}/in, .../{serial}/out
                    GET https://onlinejudge.u-aizu.ac.jp/api/resources/descriptions/en/{id}   (time and memory limit)
                    one request per second -> <SC_MODEL_ONLY>/tests/{id}/{serial}.in|.out, limits.json
  judge  (WSL, python3): every model-only answer (code as in model_only.code_of) through code/judge.py
                    with the AOJ limits; all tests, stop at the first failure -> <SC_MODEL_ONLY>/verdicts.json
  summary (Windows): verdict counts per model and problem
                    -> results/model_only/correctness.json
The similarity on correct answers only: SC_MO_VERDICTS=<SC_MODEL_ONLY>/verdicts.json model_only.py analyze.
Model answers are executed only inside the judge sandbox (no network, CPU/memory/file limits); no participant program
is executed.
"""
import collections
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

MO = Path(os.environ.get("SC_MODEL_ONLY", "work/model_only"))
ROOT = Path(__file__).resolve().parents[1]
IDS = [str(4096 + k) for k in range(13)]  # p01..p13 = AOJ 4096..4108 (model_only.PROBLEMS: p{k} -> 794 + k as PCK no.)
UA = {"User-Agent": "research-client"}


def get(url, raw=False):
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                b = r.read()
            return b if raw else json.loads(b.decode("utf-8"))
        except Exception:  # noqa: BLE001
            time.sleep(10 * (k + 1))
        finally:
            time.sleep(1.0)
    raise RuntimeError(url)


def fetch():
    limits = {}
    for pid in IDS:
        d = MO / "tests" / pid
        d.mkdir(parents=True, exist_ok=True)
        desc = get(f"https://onlinejudge.u-aizu.ac.jp/api/resources/descriptions/en/{pid}")
        limits[pid] = dict(time_limit=desc.get("time_limit"), memory_limit=desc.get("memory_limit"))
        head = get(f"https://judgedat.u-aizu.ac.jp/testcases/{pid}/header")["headers"]
        for h in head:
            s = h["serial"]
            for ext in ("in", "out"):
                f = d / f"{s}.{ext}"
                if not f.exists():
                    f.write_bytes(get(f"https://judgedat.u-aizu.ac.jp/testcases/{pid}/{s}/{ext}", raw=True))
        print(pid, len(head), "cases", limits[pid], flush=True)
    (MO / "tests" / "limits.json").write_text(json.dumps(limits, indent=1), encoding="utf-8")


def judge():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import judge as J
    import model_only as M
    limits = json.loads((MO / "tests" / "limits.json").read_text(encoding="utf-8"))
    pid_of = {f"p{k + 1:02d}": IDS[k] for k in range(13)}
    out_f = MO / "verdicts.json"
    res = json.loads(out_f.read_text(encoding="utf-8")) if out_f.exists() else {}
    files = sorted((MO / "raw").glob("*/*.json"))
    for n, f in enumerate(files):
        key = f"{f.parent.name}/{f.name}"
        if key in res:
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        code = M.code_of(r["text"])
        pid = pid_of[r["problem"]]
        lim = limits[pid]
        v = J.judge("C++", code, MO / "tests" / pid, float(lim["time_limit"]), int(lim["memory_limit"]) // 1024,
                    float_eps=float(os.environ.get("SC_FLOAT_EPS", "1e-6")))
        res[key] = dict(alias=r["alias"], problem=r["problem"], verdict=v["verdict"],
                        passed=v.get("passed", 0), n_cases=v.get("n_cases"))
        if n % 20 == 0:
            out_f.write_text(json.dumps(res), encoding="utf-8")
            print(n, len(files), key, v["verdict"], flush=True)
    out_f.write_text(json.dumps(res), encoding="utf-8")


def summary():
    res = json.loads((MO / "verdicts.json").read_text(encoding="utf-8"))
    by_m = collections.defaultdict(collections.Counter)
    by_mp = collections.defaultdict(collections.Counter)
    for v in res.values():
        by_m[v["alias"]][v["verdict"]] += 1
        by_mp[(v["alias"], v["problem"])][v["verdict"] == "AC"] += 1
    out = dict(answers=len(res),
               verdicts={m: dict(c) for m, c in by_m.items()},
               accepted_share={m: round(c["AC"] / sum(c.values()), 3) for m, c in by_m.items()},
               accepted_per_problem={f"{m}|{p}": c[True] for (m, p), c in sorted(by_mp.items())},
               note=("AOJ public judge data and limits; judge sandbox (WSL Ubuntu-22.04, g++ -O2); float tolerance "
                     "1e-6 absolute or relative; all cases until the first failure. Aggregates only."))
    d = ROOT / "results" / "model_only"
    (d / "correctness.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("answers", "verdicts", "accepted_share")}, indent=1))


if __name__ == "__main__":
    {"fetch": fetch, "judge": judge, "summary": summary}[sys.argv[1]]()
