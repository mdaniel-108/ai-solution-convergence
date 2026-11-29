"""validation of the embedding measures with own-centring (rows #2, #4, #6, #8 of the AOJ plan grid).

Same pool, views and models as code/finetune.py: UniXcoder base and fine-tuned, anonymised and
anonymised + stripped. Each embedding set is scored uncentred (should reproduce finetune/summary.json)
and centred on the pool mean, then L2-normalised. GPU, idle priority.
Aggregates only -> results/finetune/centred_validation.json.

  python -I code/centred_validation.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finetune as F  # noqa: E402

import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402


def main():
    man = json.loads((F.WORK / "manifest.json").read_text(encoding="utf-8"))
    val = [m for m in man if m["study"] == "VAL"]
    an, ap, _, _ = F.views(val)
    seen = {m["user"] for m in man if m["study"] == "TRAIN"}
    users, probs = [m["user"] for m in val], [m["problem"] for m in val]
    models = {"base": F.load_base(),
              "tuned": (AutoTokenizer.from_pretrained(F.WORK / "tuned"), AutoModel.from_pretrained(F.WORK / "tuned"))}
    res = {}
    for mname, (tok, model) in models.items():
        for vname, texts in (("anon", an), ("anon_stripped", ap)):
            E = F.embed(model, tok, [texts[m["id"]] for m in val])
            for centre in ("none", "own"):
                Ec = torch.nn.functional.normalize(E - E.mean(0, keepdim=True), dim=1) if centre == "own" else E
                r = F.val_metrics(Ec, users, probs, seen)
                res[f"{mname}|{vname}|{centre}"] = r
                F.P.log(mname, vname, centre, json.dumps({k: v for k, v in r.items() if k != "pairs"}))
        model.cpu()
        torch.cuda.empty_cache()
    (F.OUT / "centred_validation.json").write_text(json.dumps(dict(results=res, note=(
        "UniXcoder base / fine-tuned x anon / anon+stripped x centring none / own (pool mean); validation pool of "
        "finetune (held-out problems and users). Aggregates only.")), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
