"""how many AOJ accepted solutions are public, before and after ChatGPT?

Metadata only: for each PCK-origin problem (the 37 found in the CN_PCK CodeNet extract), page through
GET https://onlinejudge.u-aizu.ac.jp/api/solutions/problems/{problemId} and count accepted
solutions by `policy` (public/private), period (before / after 2022-11-30 UTC) and language.
No source code is requested. One request per second.

Raw metadata (contains AOJ user names) is cached in the local work directory (SC_AOJ_CACHE), never in Git.
Aggregates -> results/aoj_public/.

  python -I code/aoj_public_count.py
"""
from __future__ import annotations

import collections
import csv
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convergence_feasibility import CN, PCK_ORIGIN_RE, CN_PCK  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "aoj_public"
CACHE = Path(os.environ.get("SC_AOJ_CACHE", "work/aoj_cache"))
BASE = "https://onlinejudge.u-aizu.ac.jp/api/solutions/problems/{}?page={}&size={}"
CUT = datetime(2022, 11, 30, tzinfo=timezone.utc).timestamp() * 1000
SIZE = 1000


def fam(lang: str) -> str:
    l = lang.upper()
    if l.startswith("C++") or l == "C" or l.startswith("C1") or l.startswith("C9"):
        return "C/C++"
    if l.startswith("JAVA"):
        return "Java"
    if l.startswith("PYTHON") or l.startswith("PYPY"):
        return "Python"
    return "other"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "research-client"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def problems():
    meta = csv.DictReader(open(CN_PCK / "full.csv", encoding="utf-8"))
    ids = sorted({m["problem_id"] for m in meta})
    out = []
    for p in ids:
        f = CN / "problem_descriptions" / f"{p}.html"
        if f.exists() and PCK_ORIGIN_RE.search(f.read_text(encoding="utf-8", errors="replace")):
            out.append(p[-4:])  # CodeNet p00061 -> AOJ 0061
    return out


def fetch(pid):
    f = CACHE / f"{pid}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    rows, page = [], 0
    while True:
        batch = get(BASE.format(pid, page, SIZE))
        time.sleep(1.0)
        rows += batch
        if len(batch) < SIZE:
            break
        page += 1
    f.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    per, tot = [], collections.Counter()
    for pid in problems():
        rows = fetch(pid)
        c = collections.Counter()
        users = collections.defaultdict(set)
        for r in rows:
            period = "before" if r["submissionDate"] < CUT else "after"
            pol = r.get("policy") or "none"
            c[(period, pol)] += 1
            tot[(period, pol, fam(r.get("language", "")))] += 1
            if pol == "public":
                users[(period, fam(r.get("language", "")))].add(r["userId"])
        per.append(dict(problem=pid, accepted=len(rows),
                        before_public=c[("before", "public")], before_private=c[("before", "private")],
                        after_public=c[("after", "public")], after_private=c[("after", "private")],
                        before_public_users_cpp=len(users[("before", "C/C++")]),
                        after_public_users_cpp=len(users[("after", "C/C++")]),
                        after_public_users_all=len(set().union(*[v for (p, _), v in users.items() if p == "after"] or [set()]))))
        print(json.dumps(per[-1]), flush=True)
    with open(OUT / "per_problem.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per[0]))
        w.writeheader()
        w.writerows(per)
    summ = dict(problems=len(per), cut="2022-11-30 UTC",
                totals={f"{a}|{b}|{c}": n for (a, b, c), n in sorted(tot.items())},
                problems_with_ge20_public_users_after_cpp=sum(r["after_public_users_cpp"] >= 20 for r in per),
                problems_with_ge20_public_users_both_cpp=sum(r["after_public_users_cpp"] >= 20 and r["before_public_users_cpp"] >= 20 for r in per),
                note="Accepted solutions (AOJ /solutions endpoint) by policy, period and language family; metadata only.")
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
