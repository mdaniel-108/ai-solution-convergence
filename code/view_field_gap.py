"""Field gap of the fine-tuned model under each code view (TOSEM v11; review: "style is invisible to the
measure: report the gap under the raw view").

Views (finetune.views): raw (identifiers, comments and layout kept), raw_stripped (code reachable from main,
identifiers kept), anon, anon_stripped (measure #1). For each view: the RQ2 field gap (PCK 2026 vs pre-AI
CodeNet, median difference and length-adjusted effect, finetune.c1_metrics) and the validation-pool AUC
(same problem/other user over same user/other problem; low values mean the view carries author style).
Aggregates only -> results/view_field_gap/summary.json

  SC_FT_WORK=... python -I code/view_field_gap.py
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finetune as F  # noqa: E402

import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

FT_WORK = Path(os.environ["SC_FT_WORK"])
OUT = Path(__file__).resolve().parents[1] / "results" / "view_field_gap"


def main():
    man = json.loads((FT_WORK / "manifest.json").read_text(encoding="utf-8"))
    seen = {m["user"] for m in man if m["study"] == "TRAIN"}
    F.WORK = FT_WORK
    ev = [m for m in man if m["study"] in ("C1", "VAL", "PL")]
    an, ap, raw, pr = F.views(ev)
    sub = [m for m in ev if m["study"] in ("C1", "VAL")]
    row = {m["id"]: k for k, m in enumerate(sub)}
    val = [m for m in sub if m["study"] == "VAL"]
    tok, model = AutoTokenizer.from_pretrained(FT_WORK / "tuned"), AutoModel.from_pretrained(FT_WORK / "tuned")
    res = {}
    for vname, texts in (("raw", raw), ("raw_stripped", pr), ("anon", an), ("anon_stripped", ap)):
        E = F.embed(model, tok, [texts[m["id"]] for m in sub])
        lengths = {m["id"]: len(texts[m["id"]].split()) for m in sub}
        v = F.val_metrics(E[[row[m["id"]] for m in val]], [m["user"] for m in val], [m["problem"] for m in val], seen)
        c1 = F.c1_metrics(E, sub, row, lengths)["none"]
        res[vname] = dict(validation_auc=v["auc_problem_over_person"], **c1)
        print(vname, json.dumps(res[vname]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
