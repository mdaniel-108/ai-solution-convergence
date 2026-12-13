"""Export code-free, pseudonymised similarity tables for the public release (primary measure #1:
fine-tuned UniXcoder, anonymised + template-stripped, uncentred).

Writes to OUT_DIR (argument):
  aoj_{challenge,course}_solutions.csv  problem, side, solution (random ID within problem), lang, tokens,
                                        prior_solved (count of the solver's earlier first accepted solutions),
                                        returning (solver active before the cut), year
  aoj_{challenge,course}_pairs.csv.gz   problem, side, solution_a, solution_b, similarity
  field_items.csv                       item (random ID), group (PCK2026_submission_C1 | CodeNet for RQ2, tokens of
                                        the stripped view; PCK2026_submission | PCK2026_answer for RQ4),
                                        problem (P01-P13 for PCK 2026; AOJ ID for CodeNet), participant (random ID,
                                        PCK 2026 only), lang, tokens, provider, model_alias (A01..; dominant per
                                        participant and problem)
  field_pairs.csv.gz                    item_a, item_b, similarity (same group, problem and language)
No source code, prompts, answers, timestamps, user names or judge IDs are written; rows are shuffled.

  SC_FT_WORK=... SC_WORK=... SC_AOJ_CACHE=... SC_FIELD_WORK=... python -I code/export_release.py OUT_DIR
"""
from __future__ import annotations

import collections
import csv
import gzip
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aoj_analysis as A  # noqa: E402
import finetune as F  # noqa: E402

import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

RNG = random.Random(20261129)


def model():
    return AutoTokenizer.from_pretrained(A.FT_WORK / "tuned"), AutoModel.from_pretrained(A.FT_WORK / "tuned")


def nwin(tok, text, win=510):
    """number of 510-token windows the embedding averages over (as in finetune.embed)"""
    return max(1, -(-len(tok(text, add_special_tokens=False)["input_ids"]) // win))


def write_gz(path, header, rows):
    with gzip.open(path, "wt", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def aoj(which, out, tok, mod):
    units = {str(k): v for k, v in A.load_aoj(which).items()}
    w = A.WORK / which
    uids = sorted(units, key=str)
    man = [dict(id=i, uid=u, lang=units[u]["lang"], path=str(w / "in" / f"{i}.{units[u]['lang']}").replace("\\", "/"))
           for i, u in enumerate(uids)]
    an, ap = A.views(man, w)
    groups, _ = A.exclusions(units, man, w, an)
    ids = sorted({i for g in groups.values() for s in ("before", "after") for i in g[s]})
    E = F.embed(mod, tok, [ap[i] for i in ids])
    E = torch.nn.functional.normalize(E.float(), dim=1)
    row = {i: k for k, i in enumerate(ids)}
    sol_rows, pair_rows = [], []
    for p, g in groups.items():
        members = g["before"] + g["after"]
        codes = [f"s{k:02d}" for k in range(len(members))]
        RNG.shuffle(codes)
        name = dict(zip(members, codes))
        for side in ("before", "after"):
            idx = g[side]
            for i in idx:
                u = units[man[i]["uid"]]
                sol_rows.append([p, side, name[i], man[i]["lang"], len(an[i].split()), u["experience"], int(u["returning"]),
                                 datetime.fromtimestamp(u["date_ms"] / 1000, timezone.utc).year, nwin(tok, ap[i])])
            for x, a in enumerate(idx):
                for b in idx[x + 1:]:
                    if man[a]["lang"] == man[b]["lang"]:
                        pair_rows.append([p, side, name[a], name[b], round(float(E[row[a]] @ E[row[b]]), 6)])
    RNG.shuffle(sol_rows)
    RNG.shuffle(pair_rows)
    with open(out / f"aoj_{which}_solutions.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["problem", "side", "solution", "lang", "tokens", "prior_solved", "returning", "year", "windows"])
        wr.writerows(sol_rows)
    write_gz(out / f"aoj_{which}_pairs.csv.gz", ["problem", "side", "solution_a", "solution_b", "similarity"], pair_rows)
    print(which, len(groups), "problems", len(sol_rows), "solutions", len(pair_rows), "pairs")


def field(out, tok, mod):
    import field_validated as V
    # (a) PCK 2026 submissions vs CodeNet (RQ2): views and whitelist exactly as in finetune
    F.WORK = A.FT_WORK
    ft = [m for m in json.loads((A.FT_WORK / "manifest.json").read_text(encoding="utf-8"))
          if m["study"] in ("C1", "VAL", "PL")]  # the evaluation set, as in finetune.evaluate
    an_ft, ap_ft, _, _ = F.views(ft)
    c1 = [m for m in ft if m["study"] == "C1"]
    E1 = torch.nn.functional.normalize(F.embed(mod, tok, [ap_ft[m["id"]] for m in c1]).float(), dim=1)
    # (b) PCK 2026 submissions and AI answers with participants (RQ4)
    fm = json.loads((V.WORK / "manifest.json").read_text(encoding="utf-8"))
    an_f, ap_f = V.views(fm)
    E2 = torch.nn.functional.normalize(F.embed(mod, tok, [ap_f[m["id"]] for m in fm]).float(), dim=1)
    prov, alias = V.providers()
    pck_probs = sorted({m["problem"] for m in fm}, key=str)
    pname = {p: f"P{k:02d}" for k, p in enumerate(pck_probs, 1)}
    users = sorted({m["user"] for m in fm})
    ucodes = [f"U{k:02d}" for k in range(1, len(users) + 1)]
    RNG.shuffle(ucodes)
    uname = dict(zip(users, ucodes))
    aliases = sorted({a for a in alias.values() if a != "none"})
    acodes = [f"A{k:02d}" for k in range(1, len(aliases) + 1)]
    RNG.shuffle(acodes)
    aname = dict(zip(aliases, acodes), none="none")
    items, pairs = [], []
    n = 0

    def new_id():
        nonlocal n
        n += 1
        return n
    # RQ2 items (the C1 set): PCK 2026 submissions and CodeNet
    ids1 = {}
    for k, m in enumerate(c1):
        ids1[k] = new_id()
        grp = "PCK2026_submission_C1" if m["source"] == "PCK2026_AI" else "CodeNet"
        items.append([ids1[k], grp, pname.get(m["problem"], m["problem"]) if grp != "CodeNet" else m["problem"], "",
                      m["lang"], len(ap_ft[m["id"]].split()), "", "", nwin(tok, ap_ft[m["id"]])])
    by = collections.defaultdict(list)
    for k, m in enumerate(c1):
        by[(m["source"], m["problem"])].append(k)
    for ks in by.values():
        for x, a in enumerate(ks):
            for b in ks[x + 1:]:
                if c1[a]["lang"] == c1[b]["lang"]:
                    pairs.append([ids1[a], ids1[b], round(float(E1[a] @ E1[b]), 6)])
    # RQ4 items: submissions and answers with participant, provider and alias
    ids2 = {}
    for k, m in enumerate(fm):
        ids2[k] = new_id()
        grp = "PCK2026_submission" if m["source"] == "PCK2026_submission" else "PCK2026_answer"
        key = (m["user"], m["problem"])
        items.append([ids2[k], grp, pname[m["problem"]], uname[m["user"]], m["lang"], len(an_f[m["id"]].split()),
                      prov.get(key, "none"), aname[alias.get(key, "none")], nwin(tok, ap_f[m["id"]])])
    by = collections.defaultdict(list)
    for k, m in enumerate(fm):
        by[(m["source"], m["problem"])].append(k)
    for ks in by.values():
        for x, a in enumerate(ks):
            for b in ks[x + 1:]:
                if fm[a]["lang"] == fm[b]["lang"]:
                    pairs.append([ids2[a], ids2[b], round(float(E2[a] @ E2[b]), 6)])
    # re-number items randomly so IDs carry no order
    allids = [r[0] for r in items]
    perm = allids[:]
    RNG.shuffle(perm)
    remap = dict(zip(allids, perm))
    items = [[remap[r[0]]] + r[1:] for r in items]
    pairs = [[remap[a], remap[b], s] for a, b, s in pairs]
    RNG.shuffle(items)
    RNG.shuffle(pairs)
    with open(out / "field_items.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["item", "group", "problem", "participant", "lang", "tokens", "provider", "model_alias", "windows"])
        wr.writerows(items)
    write_gz(out / "field_pairs.csv.gz", ["item_a", "item_b", "similarity"], pairs)
    print("field", len(items), "items", len(pairs), "pairs")


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    tok, mod = model()
    field(out, tok, mod)
    if len(sys.argv) > 2 and sys.argv[2] == "field":
        return
    for which in ("challenge", "course"):
        A.WORK = Path(os.environ["SC_WORK_" + which.upper()])
        aoj(which, out, tok, mod)


if __name__ == "__main__":
    main()
