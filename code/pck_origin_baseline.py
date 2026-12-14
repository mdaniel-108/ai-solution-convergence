"""PCK 2026 against the pre-cut AOJ challenge problems of PCK origin (TOSEM v11; review: "earlier PCK
problems as baseline").

Measure #1 pair similarities from the release tables. AOJ side: the before (pre-cut) and after sides of the
challenge problems whose source is PC Koshien (kind PCK), 21 C/C++ solutions per side (the field comparison caps
groups at 21; release solution ids are random within a problem, so s00..s20 is a random subset), same-language pairs. PCK 2026 side: the C/C++
submissions of the field comparison. Problem-level set similarity, median gap with problem bootstrap CI and
permutation p, and the length-adjusted gap (log median tokens), with gap_stats of revision_checks.
Aggregates only -> results/pck_origin_baseline/summary.json

  python -I code/pck_origin_baseline.py work/release_data
"""
import collections
import csv
import gzip
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import revision_checks as R  # noqa: E402

OUT = R.ROOT / "results" / "pck_origin_baseline"
N = 21


def aoj_cells(data, side, kinds):
    meta = {r["problem"]: r for r in csv.DictReader(open(
        R.ROOT / "results/aoj_public_all/challenge_sources.csv", encoding="utf-8"))}
    sol = {(r["problem"], r["solution"]): r for r in csv.DictReader(open(data / "aoj_challenge_solutions.csv", encoding="utf-8"))
           if r["side"] == side and r["lang"] in ("c", "cpp")}
    first = collections.defaultdict(list)
    for (p, s), r in sol.items():
        first[p].append((int(s[1:]), s))
    keep = {p: {s for _, s in sorted(v)[:N]} for p, v in first.items()}
    cell = collections.defaultdict(list)
    with gzip.open(data / "aoj_challenge_pairs.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            p = r["problem"]
            if (r["side"] == side and (kinds is None or meta.get(p, {}).get("kind") in kinds) and r["solution_a"] in keep.get(p, ())
                    and r["solution_b"] in keep.get(p, ())
                    and sol[(p, r["solution_a"])]["lang"] == sol[(p, r["solution_b"])]["lang"]):
                cell[p].append(float(r["similarity"]))
    return {("AOJ", p): (st.mean(v), st.median(int(sol[(p, s)]["tokens"]) for s in keep[p]))
            for p, v in cell.items()}


def main():
    data = Path(sys.argv[1])
    items, pairs = R.load_field(data)
    pck = {k: v for k, v in R.field_cells(items, pairs, ("PCK2026_submission_C1",), {"c", "cpp"}).items()}
    out = {}
    for label, kinds in (("pck_origin", ("PCK",)), ("all_challenge", None)):
        for side in ("before", "after"):
            cells = dict(pck)
            cells.update(aoj_cells(data, side, kinds))
            s = R.gap_stats(cells, "PCK2026_submission_C1", "AOJ")
            s["aoj_problems"] = sum(k[0] == "AOJ" for k in cells)
            s["aoj_median"] = R.rd(st.median(v[0] for k, v in cells.items() if k[0] == "AOJ"))
            s["pck2026_median"] = R.rd(st.median(v[0] for k, v in cells.items() if k[0] != "AOJ"))
            out[f"{label}|{side}"] = s
            print(label, side, json.dumps(s), flush=True)
    out["note"] = ("Measure #1, problem-level set similarity, 21 randomly chosen C/C++ solutions per AOJ problem and side, "
                   "same-language pairs; PCK 2026 C/C++ field submissions. Different problems, so a descriptive "
                   "baseline; AOJ tokens are the anonymised view, PCK 2026 tokens the stripped view.")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
