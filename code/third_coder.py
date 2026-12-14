"""Independent third coder on the 52 adjudicated programs of the AOJ algorithm sample (TOSEM v9; minor 4).

The two LLM coders and the adjudicator share one model (Claude Opus 5.5). The 52 programs on which the coders
disagreed were labelled again, blind, by a coder of a different model (Claude Sonnet 5.5) from the code and the
codebook alone. Agreement with the adjudicated label and with each coder at program level (identical paradigm and
technique sets, as in label_audit.py) and at pair level (same / partial / different classes of the
within-problem pairs that involve at least one of the 52 programs, the other program keeping its adjudicated label).

  SC_ALGO_WORK=work/algo python -I code/third_coder.py
"""
import itertools
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_audit import cls, kappa, sig  # noqa: E402

W = Path(os.environ["SC_ALGO_WORK"]) / "codenet"
OUT = Path(__file__).resolve().parents[1] / "results" / "algorithm_discrimination"


def coder(n):
    d = {}
    for b in (1, 2, 3):
        d.update(json.loads((W / f"coder{n}_batch{b}.json").read_text(encoding="utf-8")))
    return d


def auc_rerun(adj, alt, reps=2000):
    """mean per-problem AUC of measure #1 (strict and broader contrasts) with the adjudicated labels and with the
    third coder's labels in place of the adjudicated ones for the 52 programs (per-pair similarities from
    pairs_measure1.npz; item k of the manifest is program c%04d)"""
    import numpy as np
    z = np.load(W / "pairs_measure1.npz", allow_pickle=True)
    code = {"same": 1, "different": 0, "partial": -1}

    def run(lab):
        c = np.array([code[cls(sig(lab[f"c{a:04d}"]), sig(lab[f"c{b:04d}"]))] for a, b in zip(z["a"], z["b"])])
        res = {}
        for name, keep in (("strict", lambda cc: cc >= 0), ("broader", lambda cc: np.ones_like(cc, bool))):
            per = []
            for q in np.unique(z["problem"]):
                sel = (z["problem"] == q) & keep(c)
                y, s = c[sel] == 1, z["sim"][sel]
                if y.any() and (~y).any():
                    r = np.argsort(np.argsort(s)) + 1.0
                    for v in np.unique(s):  # mid-ranks for ties
                        r[s == v] = r[s == v].mean()
                    per.append((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))
            per = np.array(per)
            rng = np.random.default_rng(11)
            bs = [per[rng.integers(0, len(per), len(per))].mean() for _ in range(reps)]
            res[name] = dict(problems=len(per), mean_auc=round(float(per.mean()), 4),
                             ci95=[round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)])
        return c, res
    c_adj, r_adj = run(adj)
    _, r_alt = run(alt)
    return dict(dump_classes_reproduced=bool((c_adj == z["cls"]).all()), adjudicated=r_adj, third_coder=r_alt)


def main():
    adj = json.loads((W / "labels_adjudicated.json").read_text(encoding="utf-8"))
    dis = json.loads((W / "adjudicator_labels.json").read_text(encoding="utf-8"))
    c3 = json.loads((W / "third" / "coder3_labels.json").read_text(encoding="utf-8"))
    c1, c2 = coder(1), coder(2)
    code = json.loads((W / "sample_code.json").read_text(encoding="utf-8"))
    prob = {k: v["problem"] for k, v in code.items()} if isinstance(code, dict) else {r["id"]: r["problem"] for r in code}
    ids = sorted(dis)
    assert set(ids) == set(c3), "third coder must label exactly the adjudicated programs"

    def agree(ref):
        return dict(identical=sum(sig(c3[k]) == sig(ref[k]) for k in ids),
                    paradigm=sum(sig(c3[k])[0] == sig(ref[k])[0] for k in ids),
                    technique=sum(sig(c3[k])[1] == sig(ref[k])[1] for k in ids))
    out = dict(programs=len(ids), coder3_model="claude-sonnet-5-5",
               vs_adjudicated=agree(adj), vs_coder1=agree(c1), vs_coder2=agree(c2),
               matches_a_coder=sum(sig(c3[k]) in (sig(c1[k]), sig(c2[k])) for k in ids),
               adjudicator_vs_coder1=sum(sig(adj[k]) == sig(c1[k]) for k in ids),
               adjudicator_vs_coder2=sum(sig(adj[k]) == sig(c2[k]) for k in ids))
    alt = dict(adj, **{k: c3[k] for k in ids})
    a, b = [], []
    for x, y in itertools.combinations(sorted(adj), 2):
        if prob[x] == prob[y] and (x in dis or y in dis):
            a.append(cls(sig(adj[x]), sig(adj[y])))
            b.append(cls(sig(alt[x]), sig(alt[y])))
    out["pairs"] = dict(n=len(a), identical_class=sum(p == q for p, q in zip(a, b)),
                        kappa=round(kappa(a, b), 3),
                        same_vs_not_kappa=round(kappa([p == "same" for p in a], [q == "same" for q in b]), 3))
    out["auc_measure1"] = auc_rerun(adj, alt)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "third_coder.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
