"""did the AOJ solver population change at the 2022-11-30 cut? (metadata only, no network)

Reads the accepted-solution metadata cached by code/aoj_public_count_all.py (submission date,
policy, language, user) for all 2,504 queried problems. For challenge and course problems
separately, and before vs after the cut:
  * accepted solutions by language family (share)
  * distinct solvers; share of after-cut solvers already active before the cut ("returning")
  * solver experience: problems the solver had accepted (anywhere on AOJ, among queried problems)
    before their accepted solution to this problem (median and quartiles over solutions)
User names stay in the local work directory cache; aggregates only ->
results/aoj_public_all/population.json.

  python -I code/aoj_population.py
"""
from __future__ import annotations

import bisect
import collections
import json
import os
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aoj_public_count import CUT, fam  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "aoj_public_all"
CACHE = Path(os.environ.get("SC_AOJ_CACHE", "work/aoj_cache")) / "all"


def quart(x):
    if not x:
        return None
    q = st.quantiles(x, n=4) if len(x) > 1 else [x[0]] * 3
    return dict(q1=q[0], median=q[1], q3=q[2], n=len(x))


def main():
    recs = []  # (date, user, problem, lang family, category)
    for f in CACHE.glob("*.json"):
        if f.name.startswith("_"):
            continue
        pid = f.stem
        cat = "challenge" if pid.isdigit() else "course"
        for date, pol, lang, user in json.loads(f.read_text(encoding="utf-8")):
            recs.append((date, user, pid, fam(lang), cat))
    recs.sort()
    # first accepted solution per user and problem; each user's sorted first-AC dates (experience)
    first = {}
    for d, u, p, l, c in recs:
        first.setdefault((u, p), (d, l, c))
    dates = collections.defaultdict(list)
    for (u, p), (d, l, c) in first.items():
        dates[u].append(d)
    for u in dates:
        dates[u].sort()
    before_users = {u for (u, p), (d, l, c) in first.items() if d < CUT}
    res = {}
    for cat in ("challenge", "course"):
        out = {}
        for side in ("before", "after"):
            sel = [(u, p, d, l) for (u, p), (d, l, c) in first.items() if c == cat and (d < CUT) == (side == "before")]
            langs = collections.Counter(l for *_, l in sel)
            users = {u for u, *_ in sel}
            exp = [bisect.bisect_left(dates[u], d) for u, p, d, l in sel]
            out[side] = dict(
                first_accepted_solutions=len(sel), distinct_solvers=len(users),
                language_share={k: round(v / len(sel), 4) for k, v in sorted(langs.items())},
                prior_problems_solved=quart(exp),
                share_solvers_active_before_cut=round(len(users & before_users) / len(users), 4) if side == "after" else None)
        res[cat] = out
    (OUT / "population.json").write_text(json.dumps(dict(
        results=res, cut="2022-11-30 UTC",
        note=("First accepted solution per user and problem, over the 2,504 queried problems (>= 40 solvers); all "
              "policies (public and private); prior_problems_solved = the solver's first accepted solutions to other "
              "queried problems before this one. Metadata only, aggregates only.")), indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
