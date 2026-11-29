"""Figure 4 data: per-problem mechanism values (answers in hand vs the same people's accepted submissions)
with the primary measure (#1: fine-tuned UniXcoder, anonymised + template-stripped, uncentred).

Reuses the units, views and mechanism definition of field_validated (same manifest in SC_WORK, already
pruned). Output: one row per problem, problems labelled P01-P13 in judge order; aggregates only (mean pairwise
cosine and counts) -> results/field_validated/mechanism_per_problem.csv.

  SC_FT_WORK=... SC_WORK=... python -I code/field_per_problem.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import field_validated as V  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402


def main():
    man = json.loads((V.WORK / "manifest.json").read_text(encoding="utf-8"))
    _, ap = V.views(man)
    tok = AutoTokenizer.from_pretrained(V.FT_WORK / "tuned")
    model = AutoModel.from_pretrained(V.FT_WORK / "tuned")
    E = V.F.embed(model, tok, [ap[m["id"]] for m in man])
    langs = [m["lang"] for m in man]
    rows = []
    for i, p in enumerate(sorted({m["problem"] for m in man}, key=str), 1):
        s = [k for k, m in enumerate(man) if m["problem"] == p and m["source"] == "PCK2026_submission"]
        a = [k for k, m in enumerate(man) if m["problem"] == p and m["source"] == "PCK2026_AI_answer"]
        users = {man[k]["user"] for k in a}
        s_same = [k for k in s if man[k]["user"] in users]
        sub, ans, allsub = V.mean_cos(E, s_same, langs), V.mean_cos(E, a, langs), V.mean_cos(E, s, langs)
        rows.append(dict(problem=f"P{i:02d}", submissions=len(s), answers=len(a), submissions_same_people=len(s_same),
                         sim_submissions_all=None if allsub is None else round(allsub, 4),
                         sim_submissions_same_people=None if sub is None else round(sub, 4),
                         sim_answers=None if ans is None else round(ans, 4)))
    out = V.OUT / "mechanism_per_problem.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
