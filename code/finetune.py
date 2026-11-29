"""a similarity measure that tracks the solution, not the author.

Two remedies for the failed validation (embeddings track the author's style/template as much as the
problem; results/placebo_validation/):
  (1) template stripping: keep only code reachable from main (code/prune.mjs);
  (2) contrastive fine-tuning of UniXcoder on pre-AI CodeNet AOJ C++ solutions to problems DISJOINT from
      every evaluation problem: positives = two different users' solutions to the same problem; hard
      negatives = the anchor user's own solution to another problem; in-batch InfoNCE (temperature 0.05).
      Each training example is stripped or not at random (augmentation).
Evaluation, for model in (base, tuned) x view in (anon, anon_stripped):
  * validation (held-out problems and held-out users; also restricted to users never seen in training): AUC of
    "same problem, other user" over "same user, other problem", MAP@R;
  * placebo cuts 2014/2016/2018 (late - early per problem);
  * C1: PCK 2026 vs pre-AI CodeNet PCK-origin problems (uncentred and own-centred; OLS length adjustment).
Code, stripped code, embeddings and the model stay in the local work directory (SC_WORK); aggregates only ->
results/finetune/.

  python -I code/finetune.py prepare
  node code/prune.mjs <SC_WORK>/manifest.json <SC_WORK>/pruned     (run by `prune`)
  python -I code/finetune.py prune
  python -I code/finetune.py train
  python -I code/finetune.py evaluate
"""
from __future__ import annotations

import collections
import csv
import json
import math
import os
import random
import re
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_pilot as P  # noqa: E402  (idle priority, 1 thread, GPU cap, offline)
import placebo_validation as T  # noqa: E402
import style_check as S  # noqa: E402

import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

WORK = Path(os.environ.get("SC_WORK", "work/finetune"))
OUT = P.ROOT / "results" / "finetune"
EXT = {"C": "c", "C++": "cpp", "Java": "java"}
TRAIN_CAP = 40          # solutions per training problem
STEPS, BATCH_P, MAX_LEN, LR, TAU = int(os.environ.get("SC_STEPS", "1500")), 16, 384, 2e-5, 0.05
NONASCII = re.compile(r"[^\x00-\x7f]")


# ---------------------------------------------------------------- units
def prepare():
    (WORK / "in").mkdir(parents=True, exist_ok=True)
    man = []

    def add(study, lang, code, **meta):
        i = len(man)
        f = WORK / "in" / f"{i}.{EXT[lang]}"
        f.write_text(NONASCII.sub("?", S.nocomment(code)), encoding="utf-8")
        man.append(dict(id=i, lang=EXT[lang], path=str(f).replace("\\", "/"), study=study, **meta))

    for src, prob, lang, code in P.load():
        add("C1", lang, code, source=src, problem=prob)
    first = T.first_cpp()
    placebo, val, meta = T.build_units(first)
    eval_probs = {meta[s][1] for _, s in val} | {k[1] for k in placebo} | {m["problem"] for m in man}
    # also the AOJ problems of the same-problem before/after studies (AOJ id -> CodeNet p0xxxx)
    rows = csv.DictReader(open(P.ROOT / "results/aoj_public_all/per_problem.csv", encoding="utf-8"))
    eval_probs |= {"p" + r["problem"].zfill(5) for r in rows if r["problem"].isdigit()
                   and int(r["before_public_users_cpp"]) >= 21 and int(r["after_public_users_cpp"]) >= 21}
    rng = random.Random(P.SEED)
    by_p = collections.defaultdict(list)
    val_users = {u for u, _ in val}  # validation users never appear in training
    for (u, p), m in first.items():
        if p not in eval_probs and u not in val_users:
            by_p[p].append((u, m["submission_id"]))
    train = []
    for p in sorted(by_p):
        L = sorted(by_p[p])
        if len(L) >= 4:
            train += [(u, p, s) for u, s in rng.sample(L, min(TRAIN_CAP, len(L)))]
    code = T.fetch_code(sorted({s for l in placebo.values() for s in l} | {s for _, s in val} | {s for *_, s in train}))
    for u, p, s in train:
        if s in code:
            add("TRAIN", "C++", code[s], user=u, problem=p)
    for u, s in val:
        if s in code:
            add("VAL", "C++", code[s], user=u, problem=meta[s][1])
    for (cut, prob, side), sids in sorted(placebo.items()):
        for s in sids:
            if s in code:
                add("PL", "C++", code[s], cut=cut, problem=prob, side=side)
    (WORK / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    P.log("manifest", collections.Counter(m["study"] for m in man),
          "train problems", len({m["problem"] for m in man if m["study"] == "TRAIN"}),
          "overlap with eval problems", len({m["problem"] for m in man if m["study"] == "TRAIN"} & eval_probs))


def prune():
    subprocess.run(["node", str(Path(__file__).with_name("prune.mjs")), str(WORK / "manifest.json"),
                    str(WORK / "pruned")], check=True, creationflags=0x40 if sys.platform == "win32" else 0)


def views(man):
    """anon and anon_stripped text per id (anonymisation whitelist from CodeNet only)"""
    raw = {m["id"]: Path(m["path"]).read_text(encoding="utf-8") for m in man}
    pr = {m["id"]: (WORK / "pruned" / f"{m['id']}.{m['lang']}").read_text(encoding="utf-8") for m in man}
    lang = {m["id"]: {"c": "C", "cpp": "C++", "java": "Java"}[m["lang"]] for m in man}
    wl = S.whitelists([("CodeNet", None, lang[m["id"]], raw[m["id"]]) for m in man
                       if m.get("source", "CodeNet") != "PCK2026_AI"])
    an = {i: S.make_anon(wl[lang[i]])(raw[i]) for i in raw}
    ap = {i: S.make_anon(wl[lang[i]])(pr[i]) for i in pr}
    return an, ap, raw, pr


# ---------------------------------------------------------------- model
def load_base():
    path = P.local("microsoft/unixcoder-base")
    return AutoTokenizer.from_pretrained(path), AutoModel.from_pretrained(path)


def pool(model, ids, mask):
    h = model(input_ids=ids, attention_mask=mask).last_hidden_state
    m = mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1)


def batch_tok(tok, texts, max_len):
    ids = [[tok.cls_token_id] + (tok(t, add_special_tokens=False)["input_ids"] or [tok.unk_token_id])[:max_len - 2]
           + [tok.sep_token_id] for t in texts]
    n = max(map(len, ids))
    x = torch.full((len(ids), n), tok.pad_token_id)
    m = torch.zeros((len(ids), n), dtype=torch.long)
    for k, s in enumerate(ids):
        x[k, :len(s)] = torch.tensor(s)
        m[k, :len(s)] = 1
    return x.to(P.DEV), m.to(P.DEV)


def train():
    man = json.loads((WORK / "manifest.json").read_text(encoding="utf-8"))
    tr = [m for m in man if m["study"] == "TRAIN"]
    an, ap, _, _ = views(tr)
    by_p = collections.defaultdict(list)
    by_u = collections.defaultdict(list)
    for m in tr:
        by_p[m["problem"]].append(m)
        by_u[m["user"]].append(m)
    probs = sorted(p for p, L in by_p.items() if len({m["user"] for m in L}) >= 2)
    tok, model = load_base()
    model.to(P.DEV).train()
    model.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * max(0.0, 1 - s / STEPS))
    scaler = torch.amp.GradScaler("cuda")
    rng = random.Random(P.SEED)
    text = lambda m: (ap if rng.random() < 0.5 else an)[m["id"]]  # noqa: E731
    t0 = time.time()
    for step in range(STEPS):
        ps = rng.sample(probs, BATCH_P)
        A, B, H = [], [], []
        for p in ps:
            a, b = rng.sample(by_p[p], 2)
            while b["user"] == a["user"]:
                a, b = rng.sample(by_p[p], 2)
            own = [m for m in by_u[a["user"]] if m["problem"] not in ps]
            h = rng.choice(own) if own else rng.choice(by_p[rng.choice([q for q in probs if q not in ps])])
            A.append(text(a)), B.append(text(b)), H.append(text(h))
        with torch.autocast("cuda", dtype=torch.float16):
            ea = torch.nn.functional.normalize(pool(model, *batch_tok(tok, A, MAX_LEN)), dim=1)
            ec = torch.nn.functional.normalize(pool(model, *batch_tok(tok, B + H, MAX_LEN)), dim=1)
            logits = (ea @ ec.T).float() / TAU
            loss = torch.nn.functional.cross_entropy(logits, torch.arange(len(A), device=P.DEV))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 50 == 0:
            P.log(f"step {step}/{STEPS} loss {loss.item():.4f} {time.time() - t0:.0f}s")
    model.save_pretrained(WORK / "tuned")
    tok.save_pretrained(WORK / "tuned")
    (WORK / "train_info.json").write_text(json.dumps(dict(
        train_problems=len(probs), train_solutions=len(tr), train_users=len(by_u), steps=STEPS,
        batch_problems=BATCH_P, max_len=MAX_LEN, lr=LR, tau=TAU, seconds=round(time.time() - t0))), encoding="utf-8")


@torch.no_grad()
def embed(model, tok, texts, win=510, bs=32):
    """mean-pooled embedding over 510-token windows (as in the pilot), windows weighted by length"""
    model.to(P.DEV).eval().half()
    wins = []
    for k, t in enumerate(texts):
        ids = tok(t, add_special_tokens=False)["input_ids"] or [tok.unk_token_id]
        for s in range(0, len(ids), win):
            wins.append((k, ids[s:s + win]))
    order = sorted(range(len(wins)), key=lambda j: len(wins[j][1]))
    acc = torch.zeros(len(texts), model.config.hidden_size)
    wt = torch.zeros(len(texts))
    for b in range(0, len(order), bs):
        chunk = [wins[j] for j in order[b:b + bs]]
        n = max(len(c[1]) for c in chunk) + 2
        x = torch.full((len(chunk), n), tok.pad_token_id)
        m = torch.zeros((len(chunk), n), dtype=torch.long)
        for r, (_, s) in enumerate(chunk):
            x[r, :len(s) + 2] = torch.tensor([tok.cls_token_id] + s + [tok.sep_token_id])
            m[r, :len(s) + 2] = 1
        h = model(input_ids=x.to(P.DEV), attention_mask=m.to(P.DEV)).last_hidden_state.float()
        m2 = m.to(P.DEV).clone()
        m2[:, 0] = 0  # drop CLS and SEP from the mean, as in the pilot
        m2[torch.arange(len(chunk)), m.sum(1) - 1] = 0
        v = (h * m2.unsqueeze(-1)).sum(1) / m2.sum(1, keepdim=True).clamp(min=1)
        for r, (k, s) in enumerate(chunk):
            acc[k] += v[r].cpu() * len(s)
            wt[k] += len(s)
        if b % (bs * 200) == 0:
            P.log("embed", b, "/", len(order))
    return torch.nn.functional.normalize(acc / wt.clamp(min=1).unsqueeze(1), dim=1)


# ---------------------------------------------------------------- evaluation
def val_metrics(E, users, probs, seen):
    G = E @ E.T
    U = np.array(users)
    Pm = np.array(probs)
    same_u, same_p = U[:, None] == U[None, :], Pm[:, None] == Pm[None, :]
    up = np.triu(np.ones(G.shape, bool), 1)
    unseen = np.array([u not in seen for u in users])
    both_unseen = unseen[:, None] & unseen[None, :]
    Gn = G.numpy()
    from sklearn.metrics import roc_auc_score

    def auc(mask):
        sp, su = Gn[same_p & ~same_u & up & mask], Gn[same_u & ~same_p & up & mask]
        if len(sp) < 50 or len(su) < 50:
            return None, 0, 0
        return round(float(roc_auc_score(np.r_[np.ones(len(sp)), np.zeros(len(su))], np.r_[sp, su])), 4), len(sp), len(su)
    a_all, nsp, nsu = auc(np.ones_like(up))
    a_un, nsp_u, nsu_u = auc(both_unseen)
    pid = {p: i for i, p in enumerate(sorted(set(probs)))}
    return dict(auc_problem_over_person=a_all, auc_users_unseen_in_training=a_un,
                map_at_r=round(T.map_at_r(E, [pid[p] for p in probs]), 4),
                same_problem_other_user=round(float(Gn[same_p & ~same_u & up].mean()), 4),
                same_user_other_problem=round(float(Gn[same_u & ~same_p & up].mean()), 4),
                pairs=dict(sp=nsp, su=nsu, sp_unseen=nsp_u, su_unseen=nsu_u))


def placebo_metrics(E, man, row):
    groups = collections.defaultdict(list)
    for m in man:
        if m["study"] == "PL":
            groups[(m["cut"], m["problem"], m["side"])].append(row[m["id"]])
    out = {}
    for centre in ("none", "own"):
        Ec = E if centre == "none" else T.centred(E, [sum((g for k, g in groups.items() if k[2] == s), [])
                                                     for s in ("early", "late")])
        res = {}
        for cut in T.CUTS:
            d = [T.mean_pair(Ec, groups[(cut, p, "late")]) - T.mean_pair(Ec, groups[(cut, p, "early")])
                 for (c, p, s) in groups if c == cut and s == "early" and (cut, p, "late") in groups]
            res[str(cut)] = dict(problems=len(d), median_late_minus_early=round(st.median(d), 4), ci95=T.boot_ci(d),
                                 abs_p95=round(sorted(abs(x) for x in d)[int(0.95 * len(d)) - 1], 4))
        out[centre] = res
    return out


def c1_metrics(E, man, row, lengths):
    c1 = [m for m in man if m["study"] == "C1"]
    out = {}
    for centre in ("none", "own"):
        if centre == "own":
            cells = collections.defaultdict(list)
            for m in c1:
                cells[(m["source"], m["lang"])].append(row[m["id"]])
            Ec = T.centred(E, list(cells.values()))
        else:
            Ec = E
        groups = collections.defaultdict(list)
        for m in c1:
            groups[(m["source"], m["problem"])].append(m)
        per = []
        for (src, prob), ms in sorted(groups.items()):
            v = [float(Ec[row[a["id"]]] @ Ec[row[b["id"]]]) for x, a in enumerate(ms) for b in ms[x + 1:]
                 if a["lang"] == b["lang"]]
            per.append((src == "PCK2026_AI", st.mean(v), math.log(st.median(lengths[m["id"]] for m in ms) + 1)))
        a = [s for g, s, _ in per if g]
        b = [s for g, s, _ in per if not g]
        d, p = S.perm_p(a, b)
        y = np.array([s for _, s, _ in per])
        L = np.array([l for *_, l in per])
        g = np.array([float(x) for x, *_ in per])

        def coef(gg):
            return float(np.linalg.lstsq(np.column_stack([np.ones_like(L), L, gg]), y, rcond=None)[0][2])
        c = coef(g)
        rr = np.random.default_rng(1)
        null = [coef(rr.permutation(g)) for _ in range(20000)]
        out[centre] = dict(pck_median=round(st.median(a), 4), codenet_median=round(st.median(b), 4), diff=d, perm_p=p,
                           length_adjusted_pck_effect=round(c, 4),
                           length_adjusted_perm_p=round((1 + sum(abs(x) >= abs(c) for x in null)) / (1 + len(null)), 5))
    return out


def evaluate():
    man = json.loads((WORK / "manifest.json").read_text(encoding="utf-8"))
    ev = [m for m in man if m["study"] in ("C1", "VAL", "PL")]
    an, ap, raw, pr = views(ev)
    seen = {m["user"] for m in man if m["study"] == "TRAIN"}
    row = {m["id"]: k for k, m in enumerate(ev)}
    ids = [m["id"] for m in ev]
    prune_log = {}
    with open(WORK / "pruned" / "prune.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            prune_log[r["id"]] = r
    kept = collections.defaultdict(list)
    for m in ev:
        r = prune_log[m["id"]]
        key = m["study"] if m["study"] != "C1" else m["source"]
        kept[key].append(r["kept"] / max(r["orig"], 1))
    strip_share = {k: dict(median_share_kept=round(st.median(v), 4), mean_share_kept=round(st.mean(v), 4),
                           files=len(v), main_found=sum(prune_log[m["id"]]["ok"] for m in ev
                                                         if (m["study"] if m["study"] != "C1" else m["source"]) == k))
                   for k, v in kept.items()}
    P.log("stripping", json.dumps(strip_share))
    val = [m for m in ev if m["study"] == "VAL"]
    vrows = [row[m["id"]] for m in val]
    results = {}
    tok_b, base = load_base()
    tok_t = AutoTokenizer.from_pretrained(WORK / "tuned")
    tuned = AutoModel.from_pretrained(WORK / "tuned")
    for mname, (tok, model) in (("base", (tok_b, base)), ("tuned", (tok_t, tuned))):
        for vname, texts in (("anon", an), ("anon_stripped", ap)):
            E = embed(model, tok, [texts[i] for i in ids])
            lengths = {i: len(texts[i].split()) for i in ids}
            r = dict(validation=val_metrics(E[vrows], [m["user"] for m in val], [m["problem"] for m in val], seen),
                     placebo=placebo_metrics(E, ev, row), c1=c1_metrics(E, ev, row, lengths))
            results[f"{mname}|{vname}"] = r
            P.log(mname, vname, json.dumps({k: v for k, v in r.items() if k != "placebo"}))
        model.cpu()
        torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    info = json.loads((WORK / "train_info.json").read_text(encoding="utf-8"))
    (OUT / "summary.json").write_text(json.dumps(dict(
        results=results, stripping=strip_share, training=info,
        note=("UniXcoder base vs contrastively fine-tuned on CodeNet AOJ C++ problems disjoint from all evaluation "
              "problems (C1, validation, placebo, AOJ before/after sets). Views: anonymised; anonymised after keeping "
              "only code reachable from main. Validation AUC = same problem/other user over same user/other problem; "
              "also restricted to pairs of users unseen in training. Aggregates only.")), indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"prepare": prepare, "prune": prune, "train": train, "evaluate": evaluate}[sys.argv[1]]()
