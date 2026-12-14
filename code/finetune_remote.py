"""run the contrastive fine-tuning step of finetune.py on another GPU machine.

Only the training step moves. It uses only the TRAIN units (pre-AI CodeNet AOJ C++ solutions to problems
disjoint from every evaluation problem), so no PCK 2026 data leaves this machine.

  export (here):   python -I code/finetune_remote.py export
                   -> <SC_WORK>/remote/train_units.jsonl (id, user, problem, anon, anon_stripped)
                      and a copy of the cached UniXcoder base snapshot in <SC_WORK>/remote/unixcoder-base
  train (remote):  python finetune_remote.py train <bundle dir>
                   -> <bundle dir>/tuned and train_info.json; copy both back into <SC_WORK>
                      and run `finetune.py evaluate` here.

The train loop is a copy of finetune.train(): same constants, seed, sampling order and loss.
"""
from __future__ import annotations

import collections
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

SEED = int(os.environ.get("SC_SEED", "2026"))  # 2026: the reported model; others: seed-variance runs
OUT_NAME = "tuned" if SEED == 2026 else f"tuned_seed{SEED}"
STEPS, BATCH_P, MAX_LEN, LR, TAU = int(os.environ.get("SC_STEPS", "1500")), 16, 384, 2e-5, 0.05


def export():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import finetune as F  # noqa: E402
    assert (F.STEPS, F.BATCH_P, F.MAX_LEN, F.LR, F.TAU) == (STEPS, BATCH_P, MAX_LEN, LR, TAU)
    man = json.loads((F.WORK / "manifest.json").read_text(encoding="utf-8"))
    tr = [m for m in man if m["study"] == "TRAIN"]
    assert all(m.get("source", "CodeNet") != "PCK2026_AI" for m in tr)
    an, ap, _, _ = F.views(tr)
    out = F.WORK / "remote"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train_units.jsonl", "w", encoding="utf-8") as fh:
        for m in tr:
            fh.write(json.dumps(dict(id=m["id"], user=m["user"], problem=m["problem"],
                                     anon=an[m["id"]], anon_stripped=ap[m["id"]])) + "\n")
    snap = Path(F.P.local("microsoft/unixcoder-base"))
    dst = out / "unixcoder-base"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(snap, dst)  # resolves the hub's links into plain files
    shutil.copy(__file__, out / Path(__file__).name)
    print("exported", len(tr), "training units from", len({m["problem"] for m in tr}), "problems to", out)


def train(bundle):
    import torch
    from transformers import AutoModel, AutoTokenizer
    bundle = Path(bundle)
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("SC_GPU_FRACTION", "0.4")))
    tr = [json.loads(line) for line in open(bundle / "train_units.jsonl", encoding="utf-8")]
    an = {m["id"]: m["anon"] for m in tr}
    ap = {m["id"]: m["anon_stripped"] for m in tr}
    by_p = collections.defaultdict(list)
    by_u = collections.defaultdict(list)
    for m in tr:
        by_p[m["problem"]].append(m)
        by_u[m["user"]].append(m)
    probs = sorted(p for p, L in by_p.items() if len({m["user"] for m in L}) >= 2)
    tok = AutoTokenizer.from_pretrained(bundle / "unixcoder-base")
    model = AutoModel.from_pretrained(bundle / "unixcoder-base")

    def pool(ids, mask):
        h = model(input_ids=ids, attention_mask=mask).last_hidden_state
        mm = mask.unsqueeze(-1).to(h.dtype)
        return (h * mm).sum(1) / mm.sum(1).clamp(min=1)

    def batch_tok(texts):
        ids = [[tok.cls_token_id] + (tok(t, add_special_tokens=False)["input_ids"] or [tok.unk_token_id])[:MAX_LEN - 2]
               + [tok.sep_token_id] for t in texts]
        n = max(map(len, ids))
        x = torch.full((len(ids), n), tok.pad_token_id)
        msk = torch.zeros((len(ids), n), dtype=torch.long)
        for k, s in enumerate(ids):
            x[k, :len(s)] = torch.tensor(s)
            msk[k, :len(s)] = 1
        return x.to(dev), msk.to(dev)

    model.to(dev).train()
    model.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * max(0.0, 1 - s / STEPS))
    scaler = torch.amp.GradScaler("cuda")
    rng = random.Random(SEED)
    if SEED != 2026:  # seed-variance runs also seed torch (dropout); the reported run's code path is unchanged
        torch.manual_seed(SEED)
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
            ea = torch.nn.functional.normalize(pool(*batch_tok(A)), dim=1)
            ec = torch.nn.functional.normalize(pool(*batch_tok(B + H)), dim=1)
            logits = (ea @ ec.T).float() / TAU
            loss = torch.nn.functional.cross_entropy(logits, torch.arange(len(A), device=dev))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 50 == 0:
            print(time.strftime("%H:%M:%S"), f"step {step}/{STEPS} loss {loss.item():.4f} {time.time() - t0:.0f}s",
                  flush=True)
    model.save_pretrained(bundle / OUT_NAME)
    tok.save_pretrained(bundle / OUT_NAME)
    (bundle / f"train_info_{SEED}.json" if SEED != 2026 else bundle / "train_info.json").write_text(json.dumps(dict(
        train_problems=len(probs), train_solutions=len(tr), train_users=len(by_u), steps=STEPS,
        batch_problems=BATCH_P, max_len=MAX_LEN, lr=LR, tau=TAU, seconds=round(time.time() - t0))), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    {"export": lambda: export(), "train": lambda: train(sys.argv[2])}[sys.argv[1]]()
