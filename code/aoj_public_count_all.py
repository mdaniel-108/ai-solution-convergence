"""public vs private accepted AOJ solutions, before and after ChatGPT, for ALL AOJ problems.

Metadata only (no source code). Problems from GET /problems (all 3,576); only problems with at
least 40 solvers are queried, since fewer cannot give 20 solvers on each side of the cut. For each,
GET /solutions/problems/{id} is paged (1,000 per page, one request per second, resumable).

The cache keeps only submissionDate, policy, language and userId (needed to count distinct
solvers); it stays in the local work directory (SC_AOJ_CACHE), never in Git.
Aggregates -> results/aoj_public_all/.

  python -I code/aoj_public_count_all.py
"""
from __future__ import annotations

import collections
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aoj_public_count import CUT, fam  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "aoj_public_all"
CACHE = Path(os.environ.get("SC_AOJ_CACHE", "work/aoj_cache")) / "all"
API = "https://onlinejudge.u-aizu.ac.jp/api"
MIN_SOLVERS = 40
SIZE = 1000


def get(url, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-client"})
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            time.sleep(10 * (k + 1))
    raise RuntimeError(f"failed: {url}")


def fetch(pid):
    f = CACHE / f"{pid}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    rows, page = [], 0
    while True:
        batch = get(f"{API}/solutions/problems/{pid}?page={page}&size={SIZE}")
        time.sleep(1.0)
        rows += [[r["submissionDate"], r.get("policy") or "none", r.get("language", ""), r["userId"]] for r in batch]
        if len(batch) < SIZE:
            break
        page += 1
    f.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    plist = CACHE / "_problems.json"
    if not plist.exists():
        plist.write_text(json.dumps(get(f"{API}/problems?page=0&size=10000")), encoding="utf-8")
    probs = [p for p in json.loads(plist.read_text(encoding="utf-8")) if p.get("solvedUser", 0) >= MIN_SOLVERS]
    print(f"{time.strftime('%H:%M:%S')} problems to query: {len(probs)}", flush=True)
    per, tot = [], collections.Counter()
    for n, p in enumerate(probs):
        rows = fetch(p["id"])
        c = collections.Counter()
        users = collections.defaultdict(set)
        for date, pol, lang, user in rows:
            period = "before" if date < CUT else "after"
            c[(period, pol)] += 1
            tot[(period, pol, fam(lang))] += 1
            if pol == "public":
                users[(period, fam(lang))].add(user)
                users[(period, "all")].add(user)
        per.append(dict(problem=p["id"], solved_users_site=p.get("solvedUser"), accepted_listed=len(rows),
                        before_public=c[("before", "public")], before_private=c[("before", "private")],
                        after_public=c[("after", "public")], after_private=c[("after", "private")],
                        before_public_users_cpp=len(users[("before", "C/C++")]),
                        after_public_users_cpp=len(users[("after", "C/C++")]),
                        before_public_users_all=len(users[("before", "all")]),
                        after_public_users_all=len(users[("after", "all")])))
        if n % 100 == 0:
            print(f"{time.strftime('%H:%M:%S')} {n}/{len(probs)}", flush=True)
    with open(OUT / "per_problem.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per[0]))
        w.writeheader()
        w.writerows(per)

    def k(thr, key_b, key_a):
        return sum(r[key_b] >= thr and r[key_a] >= thr for r in per)
    summ = dict(
        problems_listed=len(json.loads(plist.read_text(encoding="utf-8"))), problems_queried=len(per),
        cut="2022-11-30 UTC",
        totals={f"{a}|{b}|{c}": n for (a, b, c), n in sorted(tot.items(), key=lambda kv: tuple(map(str, kv[0])))},
        problems_with_public_solvers_both_periods={
            f">={t}": dict(cpp=k(t, "before_public_users_cpp", "after_public_users_cpp"),
                           all_languages=k(t, "before_public_users_all", "after_public_users_all"))
            for t in (20, 50, 100)},
        public_solvers_after_total=dict(cpp=sum(r["after_public_users_cpp"] for r in per),
                                        all_languages=sum(r["after_public_users_all"] for r in per)),
        note="Accepted solutions (AOJ /solutions endpoint) by policy, period and language family; metadata only.")
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1), flush=True)


if __name__ == "__main__":
    main()
