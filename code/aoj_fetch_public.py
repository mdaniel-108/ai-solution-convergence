"""fetch PUBLIC accepted C/C++ source code for the same-problem before/after study.

Problem set (argument): `challenge` = the 376 challenge problems, `course` = the 245 course problems
(INFO excluded), each with >= 21 distinct public C/C++ solvers on each side of 2022-11-30.
Unit: each user's FIRST accepted solution to the problem (any policy); the user is used only if that
solution is public and C/C++. Sides: before = [cut - 3 years, cut), after = [cut, 2026-11-29).
Up to PER_SIDE users per side are drawn (seed 2026). Only solutions listed as `public` are requested,
and a response whose policy is not `public` is discarded unsaved.

One request per second, resumable. Code, listings and the manifest (users as salted hashes) stay in the
local work directory (SC_AOJ_CACHE / SC_AOJ_CODE), never in Git. Aggregate counts only ->
results/aoj_code_fetch/<set>.json.

  python -I code/aoj_fetch_public.py challenge
  python -I code/aoj_fetch_public.py challenge full
    `full`: no cap per side and the before side starts 2020-08-21 (the day after Project CodeNet ends), so
    CodeNet (<= 2020-08-20) and AOJ (from 2020-08-21) together cover the whole time line; solutions
    already fetched by the capped run are reused, not requested again.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aoj_public_count import CUT, fam  # noqa: E402
from aoj_public_count_all import API, SIZE, get  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("SC_FETCH_OUT", str(ROOT / "results" / "aoj_code_fetch")))
CACHE = Path(os.environ.get("SC_AOJ_CACHE", "work/aoj_cache"))
CODE = Path(os.environ.get("SC_AOJ_CODE", str(CACHE / "code")))
PER_SIDE, MIN_USERS, SEED = 25, 21, 2026
BEFORE_START = CUT - 3 * 365.25 * 24 * 3600 * 1000
# End of the after side: the day of the original download (2026-11-29 00:00 UTC), so a later re-download
# draws the same users. Override with SC_AFTER_END (ms).
AFTER_END = int(os.environ.get("SC_AFTER_END", "1795910400000"))
SALT = os.environ.get("SC_SALT", "local-salt")


def problems(which):
    rows = csv.DictReader(open(ROOT / "results/aoj_public_all/per_problem.csv", encoding="utf-8"))
    keep = []
    for r in rows:
        p = r["problem"]
        if (which == "challenge") != p.isdigit() or p.startswith("INFO"):
            continue
        if int(r["before_public_users_cpp"]) >= MIN_USERS and int(r["after_public_users_cpp"]) >= MIN_USERS:
            keep.append(p)
    return keep


def listing(pid):
    f = CACHE / "lists" / f"{pid}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    f.parent.mkdir(parents=True, exist_ok=True)
    rows, page = [], 0
    while True:
        batch = get(f"{API}/solutions/problems/{pid}?page={page}&size={SIZE}")
        time.sleep(1.0)
        rows += [[r["judgeId"], r["submissionDate"], r.get("policy") or "none", r.get("language", ""), r["userId"]]
                 for r in batch]
        if len(batch) < SIZE:
            break
        page += 1
    f.write_text(json.dumps(rows), encoding="utf-8")
    return rows


CODENET_END = 1597968000000  # 2020-08-21 00:00 UTC in ms


def units(rows, start=None):
    first = {}
    for jid, date, pol, lang, user in sorted(rows, key=lambda r: r[1]):
        first.setdefault(user, (jid, date, pol, lang))
    sides = {"before": [], "after": []}
    for user, (jid, date, pol, lang) in sorted(first.items()):
        if pol != "public" or fam(lang) != "C/C++":
            continue
        if (BEFORE_START if start is None else start) <= date < CUT:
            sides["before"].append((jid, date, lang, user))
        elif CUT <= date < AFTER_END:
            sides["after"].append((jid, date, lang, user))
    return sides


def main():
    which = sys.argv[1]
    full = len(sys.argv) > 2 and sys.argv[2] == "full"
    cap = None if full else PER_SIDE
    start = CODENET_END if full else None
    probs = problems(which)
    random.Random(SEED).shuffle(probs)
    man_f = CODE / f"manifest_{which}{'_full' if full else ''}.jsonl"
    CODE.mkdir(parents=True, exist_ok=True)
    done = set()
    if man_f.exists():
        done = {json.loads(l)["judgeId"] for l in man_f.open(encoding="utf-8")}
    if full:  # reuse what the capped run fetched (same files), copying its manifest lines once
        capped = CODE / f"manifest_{which}.jsonl"
        if capped.exists():
            with man_f.open("a", encoding="utf-8") as fh:
                for l in capped.open(encoding="utf-8"):
                    r = json.loads(l)
                    if r["judgeId"] not in done and r["date"] >= CODENET_END:
                        fh.write(l.rstrip("\n") + "\n")
                        done.add(r["judgeId"])
    stats = collections.Counter()
    print(time.strftime("%H:%M:%S"), which, "problems", len(probs), "already fetched", len(done), flush=True)
    with man_f.open("a", encoding="utf-8") as man:
        for n, pid in enumerate(probs):
            sides = units(listing(pid), start)
            for side, lst in sides.items():
                rng = random.Random(f"{SEED}-{pid}-{side}")
                pick = lst if cap is None else rng.sample(lst, min(cap, len(lst)))
                stats[f"{side}_available_users"] += len(lst)
                for jid, date, lang, user in pick:
                    if jid in done:
                        stats[f"{side}_fetched"] += 1
                        continue
                    try:
                        d = get(f"{API}/reviews/{jid}")
                    except RuntimeError:
                        stats[f"{side}_failed"] += 1
                        continue
                    finally:
                        time.sleep(1.0)
                    if d.get("policy") != "public" or not d.get("sourceCode"):
                        stats[f"{side}_not_public_discarded"] += 1
                        continue
                    f = CODE / which / pid / f"{side}_{jid}.txt"
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text(d["sourceCode"], encoding="utf-8")
                    man.write(json.dumps(dict(judgeId=jid, problem=pid, side=side, date=date, language=lang,
                                              user=hashlib.sha256((SALT + user).encode()).hexdigest()[:16],
                                              path=str(f.relative_to(CODE)).replace("\\", "/"))) + "\n")
                    man.flush()
                    done.add(jid)
                    stats[f"{side}_fetched"] += 1
            if n % 10 == 0:
                print(time.strftime("%H:%M:%S"), n, "/", len(probs), dict(stats), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{which}{'_full' if full else ''}.json").write_text(json.dumps(dict(
        set=which, problems=len(probs), per_side_cap=cap,
        before_window=("2020-08-21" if full else "2019-11-30") + " to 2022-11-29 UTC",
        after_window="2022-11-30 to 2026-11-28 UTC", counts=dict(stats),
        note="Public accepted C/C++ first solutions per user; counts only, no code or users."), indent=1),
        encoding="utf-8")
    print(json.dumps(dict(stats), indent=1))


if __name__ == "__main__":
    main()
