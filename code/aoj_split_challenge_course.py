"""split the all-problems AOJ public/private count into Challenge and Course problems.

Reads results/aoj_public_all/per_problem.csv (aggregates written by
code/aoj_public_count_all.py). AOJ problem IDs: Challenge problems (volumes) have numeric IDs
(e.g. 0000, 2001); Course problems have a course prefix (ITP1_1_A, ALDS1_..., DSL_, GRL_, CGL_,
DPL_, NTL_, INFO1_...). The course name is the ID part before the first "_" without its digits.
Aggregates only -> results/aoj_public_all/by_category.json.

  python -I code/aoj_split_challenge_course.py
"""
from __future__ import annotations

import collections
import csv
import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results" / "aoj_public_all"
COUNTS = ("accepted_listed", "before_public", "before_private", "after_public", "after_private",
          "before_public_users_cpp", "after_public_users_cpp", "before_public_users_all", "after_public_users_all")


def category(pid: str) -> str:
    return "challenge" if pid.isdigit() else "course"


def group(pid: str) -> str:
    if pid.isdigit():
        return f"volume_{int(pid) // 100}"
    return re.sub(r"\d+$", "", pid.split("_", 1)[0])  # ITP1 -> ITP, ALDS1 -> ALDS, DSL -> DSL


def block(rows):
    s = {k: sum(int(r[k]) for r in rows) for k in COUNTS}
    s["problems"] = len(rows)
    for side in ("before", "after"):
        tot = s[f"{side}_public"] + s[f"{side}_private"]
        s[f"{side}_public_share"] = round(s[f"{side}_public"] / tot, 4) if tot else None
    s["problems_with_public_solvers_both_periods"] = {
        f">={t}": dict(cpp=sum(int(r["before_public_users_cpp"]) >= t and int(r["after_public_users_cpp"]) >= t for r in rows),
                       all_languages=sum(int(r["before_public_users_all"]) >= t and int(r["after_public_users_all"]) >= t
                                         for r in rows))
        for t in (20, 50, 100)}
    return s


def main():
    rows = list(csv.DictReader(open(OUT / "per_problem.csv", encoding="utf-8")))
    by_cat, by_grp = collections.defaultdict(list), collections.defaultdict(list)
    for r in rows:
        by_cat[category(r["problem"])].append(r)
        by_grp[(category(r["problem"]), group(r["problem"]))].append(r)
    out = dict(
        rule="challenge = numeric AOJ ID (volumes); course = ID with a course prefix (ITP, ALDS, DSL, GRL, CGL, DPL, NTL, INFO)",
        cut="2022-11-30 UTC",
        by_category={c: block(v) for c, v in sorted(by_cat.items())},
        by_group={f"{c}|{g}": block(v) for (c, g), v in sorted(by_grp.items(), key=lambda kv: (kv[0][0], kv[0][1]))},
        note="Accepted solutions by policy and period; distinct public solvers per problem. Metadata only, aggregates only.")
    (OUT / "by_category.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["by_category"], indent=1))


if __name__ == "__main__":
    main()
