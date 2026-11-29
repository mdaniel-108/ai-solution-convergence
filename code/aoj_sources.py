"""contest of origin of each AOJ challenge problem, and how many usable problems per kind.

GET /resources/descriptions/en/{id} returns a public `source` field (e.g. "7th PC Koshien,
Preliminary Round"). Only the source string, time and memory limit are kept (no statement text).
One request per second, cached in the local work directory (SC_AOJ_CACHE). Usable = distinct public C/C++
solvers on each side of 2022-11-30 (from aoj_public_all/per_problem.csv).
Output (public problem metadata and counts only) -> results/aoj_public_all/.

  python -I code/aoj_sources.py
"""
from __future__ import annotations

import collections
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aoj_public_count_all import API, get  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "aoj_public_all"
CACHE = Path(os.environ.get("SC_AOJ_CACHE", "work/aoj_cache")) / "sources.json"

KINDS = [  # first match wins
    ("PCK", r"PC Koshien|パソコン甲子園|PCK"),
    ("JOI", r"JOI|Japanese Olympiad in Informatics|日本情報オリンピック"),
    ("ICPC", r"ICPC|Collegiate|ACM"),
    ("JAG", r"JAG|Japanese Alumni Group"),
    ("university/other contest", r"Universit|大学|Contest|Camp|Cup|Festival|Programming"),
]


def kind(src: str) -> str:
    for k, pat in KINDS:
        if re.search(pat, src or "", re.I):
            return k
    return "unknown" if not src else "other"


def main():
    rows = [r for r in csv.DictReader(open(OUT / "per_problem.csv", encoding="utf-8")) if r["problem"].isdigit()]
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    for n, r in enumerate(rows):
        pid = r["problem"]
        if pid not in cache:
            try:
                d = get(f"{API}/resources/descriptions/en/{pid}")
                cache[pid] = dict(source=d.get("source") or "", time_limit=d.get("time_limit"),
                                  memory_limit=d.get("memory_limit"))
            except RuntimeError:
                cache[pid] = dict(source="", time_limit=None, memory_limit=None, failed=True)
            time.sleep(1.0)
            if n % 100 == 0:
                CACHE.write_text(json.dumps(cache), encoding="utf-8")
                print(time.strftime("%H:%M:%S"), n, "/", len(rows), flush=True)
    CACHE.write_text(json.dumps(cache), encoding="utf-8")
    out = []
    for r in rows:
        c = cache[r["problem"]]
        out.append(dict(problem=r["problem"], volume=int(r["problem"]) // 100, source=c["source"],
                        kind=kind(c["source"]), time_limit=c["time_limit"], memory_limit=c["memory_limit"],
                        before_public_users_cpp=r["before_public_users_cpp"],
                        after_public_users_cpp=r["after_public_users_cpp"]))
    with open(OUT / "challenge_sources.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    summ = {}
    for k in sorted({o["kind"] for o in out}):
        L = [o for o in out if o["kind"] == k]
        summ[k] = dict(problems=len(L), **{f"usable_ge{t}": sum(int(o["before_public_users_cpp"]) >= t and
                                                              int(o["after_public_users_cpp"]) >= t for o in L)
                                           for t in (21, 50)})
    (OUT / "challenge_sources_summary.json").write_text(json.dumps(dict(
        by_kind=summ, kinds_rule=KINDS, failed=sum(1 for o in out if cache[o["problem"]].get("failed")),
        note="AOJ challenge problems (>= 40 solvers); kind from the public `source` field; usable = distinct public "
             "C/C++ solvers on each side of 2022-11-30."), indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
