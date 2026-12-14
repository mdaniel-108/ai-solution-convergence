"""Seed variance of the fine-tuned measure (TOSEM v11; reviews: "single fine-tuning run").

The reported model (seed 2026) and three more training runs (seeds 1, 2, 3; finetune_remote.py with SC_SEED,
which also seeds torch) are evaluated on the stripped view with the same code as finetune.evaluate:
validation-pool AUC and MAP@R, second-test-pool AUC and MAP@R (the pool of revision_measure.py), and the RQ2
field gap (median difference and length-adjusted effect, PCK 2026 vs pre-AI CodeNet).

  SC_FT_WORK=... SC_FRESH_WORK=... python -I code/seed_variance.py MODEL_DIR [MODEL_DIR ...]
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finetune as F  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

FT_WORK = Path(os.environ["SC_FT_WORK"])
FRESH = Path(os.environ["SC_FRESH_WORK"])
OUT = Path(__file__).resolve().parents[1] / "results" / "seed_variance"


def main():
    man = json.loads((FT_WORK / "manifest.json").read_text(encoding="utf-8"))
    seen = {m["user"] for m in man if m["study"] == "TRAIN"}
    F.WORK = FT_WORK
    ev = [m for m in man if m["study"] in ("C1", "VAL", "PL")]
    _, ap, _, _ = F.views(ev)  # whitelist from the evaluation set, as in finetune.evaluate
    sub = [m for m in ev if m["study"] in ("C1", "VAL")]
    row = {m["id"]: k for k, m in enumerate(sub)}
    val = [m for m in sub if m["study"] == "VAL"]
    lengths = {m["id"]: len(ap[m["id"]].split()) for m in sub}
    fman = json.loads((FRESH / "manifest.json").read_text(encoding="utf-8"))
    F.WORK = FRESH
    _, apf, _, _ = F.views(fman)
    res = {}
    for d in sys.argv[1:]:
        tok, model = AutoTokenizer.from_pretrained(d), AutoModel.from_pretrained(d)
        E = F.embed(model, tok, [ap[m["id"]] for m in sub])
        Ef = F.embed(model, tok, [apf[m["id"]] for m in fman])
        v = F.val_metrics(E[[row[m["id"]] for m in val]], [m["user"] for m in val], [m["problem"] for m in val], seen)
        f = F.val_metrics(Ef, [m["user"] for m in fman], [m["problem"] for m in fman], seen)
        c1 = F.c1_metrics(E, sub, row, lengths)["none"]
        name = Path(d).name
        res[name] = dict(validation_auc=v["auc_problem_over_person"], validation_map_at_r=v["map_at_r"],
                         second_pool_auc=f["auc_problem_over_person"], second_pool_map_at_r=f["map_at_r"],
                         field_gap=c1["diff"], field_gap_length_adjusted=c1["length_adjusted_pck_effect"],
                         pck_median=c1["pck_median"], codenet_median=c1["codenet_median"])
        print(name, json.dumps(res[name]), flush=True)
        model.cpu()
        torch.cuda.empty_cache()
    keys = ["validation_auc", "second_pool_auc", "field_gap", "field_gap_length_adjusted"]
    res["summary"] = {k: dict(min=min(r[k] for n, r in res.items() if n != "summary"),
                              max=max(r[k] for n, r in res.items() if n != "summary"),
                              sd=round(float(np.std([r[k] for n, r in res.items() if n != "summary"], ddof=1)), 4))
                      for k in keys}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
