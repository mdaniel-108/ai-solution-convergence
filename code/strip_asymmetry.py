"""Field gap on programs from which template stripping removed nothing (TOSEM v9; mock review minor 5).

Stripping keeps a mean share of 0.999 of the PCK 2026 code and 0.935 of the CodeNet code. This check restricts the
RQ2 field comparison (PCK 2026 first accepted submissions vs pre-AI CodeNet, measure #1) to pairs in which neither
program lost any declaration to stripping (prune log: removed_items == 0 and kept == orig).

Release items carry no link to the work files, so each release item is matched to its work file by group, problem,
language and stripped-view token count; items whose key matches work files with different stripping status are
left out of the restricted set (they are kept in the full set). Similarities are those of the release table.

  SC_FT_WORK=... SC_FIELD_WORK=... python -I code/strip_asymmetry.py RELEASE_DATA_DIR
"""
import collections
import csv
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aoj_analysis as A  # noqa: E402
import field_validated as V  # noqa: E402
import finetune as F  # noqa: E402
import revision_checks as R  # noqa: E402

OUT = R.ROOT / "results" / "strip_asymmetry"
G = ("PCK2026_submission_C1", "CodeNet")


def flags():
    F.WORK = A.FT_WORK
    ft = [m for m in json.loads((A.FT_WORK / "manifest.json").read_text(encoding="utf-8"))
          if m["study"] in ("C1", "VAL", "PL")]
    _, ap, _, _ = F.views(ft)
    fm = json.loads((V.WORK / "manifest.json").read_text(encoding="utf-8"))
    pname = {p: f"P{k:02d}" for k, p in enumerate(sorted({m["problem"] for m in fm}, key=str), 1)}
    log = {}
    with open(A.FT_WORK / "pruned" / "prune.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            log[r["id"]] = r
    keys = collections.defaultdict(list)
    for m in ft:
        if m["study"] != "C1":
            continue
        grp = G[0] if m["source"] == "PCK2026_AI" else G[1]
        prob = pname.get(m["problem"], m["problem"]) if grp == G[0] else m["problem"]
        r = log[m["id"]]
        keys[(grp, prob, m["lang"], len(ap[m["id"]].split()))].append(r["removed_items"] == 0 and r["kept"] == r["orig"])
    return keys


def main():
    rel = Path(sys.argv[1])
    items, pairs = R.load_field(rel)
    keys = flags()
    nothing, status = set(), collections.Counter()
    for i, r in items.items():
        if r["group"] not in G:
            continue
        v = keys.get((r["group"], r["problem"], r["lang"], int(r["tokens"])), [])
        s = "unmatched" if not v else "ambiguous" if len(set(v)) > 1 else "nothing_removed" if v[0] else "some_removed"
        status[(r["group"], s)] += 1
        if s == "nothing_removed":
            nothing.add(i)
    sub = [p for p in pairs if p[0] in nothing and p[1] in nothing]
    out = dict(items={f"{g}|{s}": n for (g, s), n in sorted(status.items())},
               pairs_full=sum(items[a]["group"] in G for a, _, _ in pairs),
               pairs_nothing_removed=len(sub))
    for name, langs in (("all_languages", None), ("cpp_only", {"cpp"})):
        out[name] = dict(full=R.gap_stats(R.field_cells(items, pairs, G, langs), *G),
                         nothing_removed=R.gap_stats(R.field_cells(items, sub, G, langs), *G))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
