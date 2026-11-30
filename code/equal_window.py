"""flag for an after window of exactly the length of the before window (36 months).

The before window is [30 Nov 2019, 30 Nov 2022); the equal after window is [30 Nov 2022, 30 Nov 2025). The released
code-free solution tables carry only the calendar year, so this script rebuilds the analysed AOJ samples exactly as
export_release.py does (same units, views, exclusions and seed), matches each analysed solution to its released
row by (problem, side, lang, tokens, prior_solved, returning, year), and adds a column `after_36m` (1 if the solution
lies on the before side or was submitted before 30 Nov 2025, else 0). No timestamp is written.

  SC_FT_WORK=... SC_AOJ_CACHE=... SC_WORK_CHALLENGE=... SC_WORK_COURSE=... python -I code/equal_window.py DATA_DIR
"""
from __future__ import annotations

import collections
import csv
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aoj_analysis as A  # noqa: E402

END_MS = datetime(2025, 11, 30, tzinfo=timezone.utc).timestamp() * 1000


def flag(which, data):
    A.WORK = Path(os.environ["SC_WORK_" + which.upper()])
    w = A.WORK / which
    units = A.load_aoj(which)
    uids = sorted(units, key=str)
    man = [dict(id=i, uid=u, lang=units[u]["lang"], path=str(w / "in" / f"{i}.{units[u]['lang']}").replace("\\", "/"))
           for i, u in enumerate(uids)]
    an, _ = A.views(man, w)
    groups, _ = A.exclusions(units, man, w, an)
    late = collections.Counter()   # key -> analysed solutions after 30 Nov 2025
    total = collections.Counter()  # key -> analysed solutions
    for p, g in groups.items():
        for side in ("before", "after"):
            for i in g[side]:
                u = units[man[i]["uid"]]
                k = (p, side, man[i]["lang"], str(len(an[i].split())), str(u["experience"]), str(int(u["returning"])),
                     str(datetime.fromtimestamp(u["date_ms"] / 1000, timezone.utc).year))
                total[k] += 1
                late[k] += side == "after" and u["date_ms"] >= END_MS
    f = data / f"aoj_{which}_solutions.csv"
    rows = list(csv.DictReader(open(f, encoding="utf-8")))
    stats = collections.Counter()
    for r in rows:
        k = (r["problem"], r["side"], r["lang"], r["tokens"], r["prior_solved"], r["returning"], r["year"])
        if total[k] == 0:
            stats["unmatched"] += 1
            r["after_36m"] = ""
        elif late[k] in (0, total[k]):
            r["after_36m"] = "0" if late[k] else "1"
            stats["matched"] += 1
        else:
            stats["ambiguous"] += 1
            r["after_36m"] = ""
    stats["late_after"] = sum(r["after_36m"] == "0" for r in rows)
    cols = ["problem", "side", "solution", "lang", "tokens", "prior_solved", "returning", "year", "after_36m"]
    with open(f, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        wr.writerows({c: r[c] for c in cols} for r in rows)
    print(which, dict(stats))


if __name__ == "__main__":
    for which in ("challenge", "course"):
        flag(which, Path(sys.argv[1]))
