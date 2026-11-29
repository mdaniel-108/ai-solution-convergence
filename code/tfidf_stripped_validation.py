"""validation of token TF-IDF on the anonymised and the anonymised + template-stripped view.

Same validation pool as code/finetune.py (300 users, 5,916 C++ solutions, 100 problems), same views
(read from SC_WORK). Token TF-IDF over 1-3-grams of the anonymised token stream, fitted on the pool,
reduced to 256 dimensions by truncated SVD (as in placebo_validation); centring none / own (pool mean).
Aggregates only -> results/finetune/tfidf_validation.json.

  python -I code/tfidf_stripped_validation.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finetune as F  # noqa: E402

import torch  # noqa: E402
from sklearn.decomposition import TruncatedSVD  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402


def main():
    man = json.loads((F.WORK / "manifest.json").read_text(encoding="utf-8"))
    val = [m for m in man if m["study"] == "VAL"]
    an, ap, _, _ = F.views(val)
    seen = {m["user"] for m in man if m["study"] == "TRAIN"}
    res = {}
    for vname, texts in (("anon", an), ("anon_stripped", ap)):
        tv = TfidfVectorizer(ngram_range=(1, 3), token_pattern=r"[A-Za-z_]\w*|\d+|\S", sublinear_tf=True,
                             lowercase=False, min_df=2, dtype="float32")
        X = tv.fit_transform(texts[m["id"]] for m in val)
        E = torch.tensor(TruncatedSVD(256, random_state=F.P.SEED).fit_transform(X), dtype=torch.float32)
        for centre in ("none", "own"):
            Ec = E - E.mean(0, keepdim=True) if centre == "own" else E
            Ec = torch.nn.functional.normalize(Ec, dim=1)
            r = F.val_metrics(Ec, [m["user"] for m in val], [m["problem"] for m in val], seen)
            res[f"token_tfidf|{vname}|{centre}"] = r
            F.P.log(vname, centre, json.dumps(r))
    F.OUT.mkdir(parents=True, exist_ok=True)
    (F.OUT / "tfidf_validation.json").write_text(json.dumps(dict(results=res, note=(
        "Token TF-IDF 1-3-grams, truncated SVD 256, validation pool of finetune (held-out problems and users); "
        "AUC = same problem/other user over same user/other problem. Aggregates only.")), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
