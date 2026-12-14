"""Model-only baseline: AI answers to the 13 PCK 2026 problems sampled without participants (TOSEM v10; mock
review question 2).

The session's dominant aliases were gpt-4o (162 of 216 participant-problem units), claude-haiku-4.5-low (32) and
gemini-3.1-flash-lite-low (8). Each model receives the session's problem PDF as a native file attachment (as the
system sent attached PDFs, referenceMode "native") and a request for a complete C++ program, with the session's settings for that alias
(proxy config of the deployed system: no system prompt without attached files; Haiku 4.5 without extended thinking;
Gemini Flash-Lite with low reasoning; provider defaults otherwise). Only the problem PDFs leave the machine; no
participant data are sent.

  sample MODEL N   draw N answers per problem (resumable); MODEL in claude-haiku-4.5-low | gpt-4o | gemini-3.1-flash-lite-low
  analyze          strip, anonymize and embed the C++ code of the answers with measure #1 and compare per problem with
                   the session's AI answers in hand, its accepted submissions and pre-AI CodeNet (C++ pairs only)

  SC_MODEL_ONLY=work/model_only SC_FT_WORK=... SC_FIELD_WORK=... python -I code/model_only.py sample claude-haiku-4.5-low 21
"""
import collections
import csv
import gzip
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

MO = Path(os.environ.get("SC_MODEL_ONLY", "work/model_only"))
OUT = Path(__file__).resolve().parents[1] / "results" / "model_only"
PROBLEMS = {f"p{k:02d}": str(794 + k) for k in range(1, 14)}  # statement file -> judge problem id of the session
PROMPT = "この問題を C++ で解く完全なプログラムを書いてください。"
MODELS = {  # alias -> (provider, model id, settings of the deployed proxy)
    "claude-haiku-4.5-low": ("anthropic", "claude-haiku-4-5", dict(max_tokens=4096)),
    "gpt-4o": ("openai", "gpt-4o", {}),
    "gemini-3.1-flash-lite-low": ("gemini", "gemini-3.1-flash-lite", dict(reasoning_effort="low")),
}
SESSION_UNITS = {"gpt-4o": 162, "claude-haiku-4.5-low": 32, "gemini-3.1-flash-lite-low": 8}  # dominant-alias units
FENCE = re.compile(r"```([A-Za-z0-9+#]*)[^\n]*\n(.*?)```", re.S)


def pdf_b64(p):
    import base64
    return base64.b64encode((MO / "problems" / f"{p}.pdf").read_bytes()).decode()


def call(alias, p):
    prov, model, kw = MODELS[alias]
    data = pdf_b64(p)
    if prov == "anthropic":
        import anthropic
        content = [{"type": "text", "text": PROMPT},
                   {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": data}}]
        r = anthropic.Anthropic().messages.create(model=model, messages=[{"role": "user", "content": content}], **kw)
        return "".join(b.text for b in r.content if b.type == "text"), dict(input=r.usage.input_tokens,
                                                                               output=r.usage.output_tokens)
    content = [{"type": "text", "text": PROMPT},
               {"type": "file", "file": {"filename": f"{p}.pdf", "file_data": "data:application/pdf;base64," + data}}]
    if prov == "openai":
        import openai
        r = openai.OpenAI().chat.completions.create(model=model, messages=[{"role": "user", "content": content}], **kw)
        return r.choices[0].message.content, dict(input=r.usage.prompt_tokens, output=r.usage.completion_tokens)
    import ssl  # Gemini native API (its OpenAI-compatible endpoint takes no PDF file parts)
    import urllib.request
    body = dict(contents=[dict(role="user", parts=[dict(text=PROMPT),
                                                   dict(inline_data=dict(mime_type="application/pdf", data=data))])],
                generationConfig=dict(thinkingConfig=dict(thinkingLevel=kw["reasoning_effort"])))
    req = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                                 data=json.dumps(body).encode(), method="POST",
                                 headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"], "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300, context=ssl.create_default_context()) as resp:
        j = json.loads(resp.read())
    text = "".join(x.get("text", "") for x in j["candidates"][0]["content"]["parts"] if not x.get("thought"))
    u = j.get("usageMetadata", {})
    return text, dict(input=u.get("promptTokenCount", 0),
                      output=u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0))


def sample(alias, n):
    d = MO / "raw" / alias
    d.mkdir(parents=True, exist_ok=True)
    for k in range(n):
        for p in PROBLEMS:
            f = d / f"{p}_{k:02d}.json"
            if f.exists():
                continue
            for attempt in range(5):
                try:
                    text, usage = call(alias, p)
                    break
                except Exception as e:  # rate limits and transient errors
                    print(alias, p, k, type(e).__name__, str(e)[:200], flush=True)
                    time.sleep(10 * (attempt + 1))
            else:
                raise SystemExit("giving up")
            f.write_text(json.dumps(dict(alias=alias, problem=p, k=k, text=text, usage=usage), ensure_ascii=False),
                         encoding="utf-8")
        print(alias, "round", k + 1, "of", n, flush=True)
    tot = collections.Counter()
    for f in d.glob("*.json"):
        tot.update(json.loads(f.read_text(encoding="utf-8"))["usage"])
    print("tokens", dict(tot))


def code_of(text):
    """the longest fenced C/C++ block of the answer (any fenced block if none is labelled)"""
    blocks = FENCE.findall(text or "")
    cpp = [b for lang, b in blocks if lang.lower() in ("cpp", "c++", "cc", "cxx", "c")]
    pool = cpp or [b for _, b in blocks]
    return max(pool, key=len) if pool else None


def analyze():
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    import field_validated as V
    import finetune as F
    import scale_and_length as SL
    import style_check as S
    # model-only answers -> work dir with the field pipeline's preprocessing
    verd = os.environ.get("SC_MO_VERDICTS")  # set: only answers that passed the AOJ tests (model_only_judge.py)
    verd = json.loads(Path(verd).read_text(encoding="utf-8")) if verd else None
    SUBSET = [s for s in os.environ.get("SC_MO_PROBLEMS", "").split(",") if s]  # e.g. the problems with correct answers
    tag = ("_correct" if verd else "") + ("_subset" if SUBSET else "")
    work = MO / ("work" + tag)
    (work / "in").mkdir(parents=True, exist_ok=True)
    man, nocode = [], collections.Counter()
    for f in sorted((MO / "raw").glob("*/*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        code = code_of(r["text"])
        if verd is not None and verd[f"{f.parent.name}/{f.name}"]["verdict"] != "AC":
            continue
        if SUBSET and r["problem"] not in SUBSET:
            continue
        if not code:
            nocode[r["alias"]] += 1
            continue
        i = len(man)
        g = work / "in" / f"{i}.cpp"
        g.write_text(F.NONASCII.sub("?", S.nocomment(code)), encoding="utf-8")
        man.append(dict(id=i, lang="cpp", path=str(g).replace("\\", "/"), source="model_only:" + r["alias"],
                        problem=PROBLEMS[r["problem"]], user=""))
    (work / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    subprocess.run(["node", str(Path(__file__).with_name("prune.mjs")), str(work / "manifest.json"), str(work / "pruned")],
                   check=True, creationflags=0x40 if sys.platform == "win32" else 0)
    tok = AutoTokenizer.from_pretrained(V.FT_WORK / "tuned")
    mod = AutoModel.from_pretrained(V.FT_WORK / "tuned")
    V.WORK, field_work = work, V.WORK
    _, ap_mo = V.views(man)
    V.WORK = field_work
    fm = [m for m in json.loads((field_work / "manifest.json").read_text(encoding="utf-8")) if m["lang"] == "cpp"]
    _, ap_f = V.views(fm)
    E_mo = torch.nn.functional.normalize(F.embed(mod, tok, [ap_mo[m["id"]] for m in man]).float(), dim=1).numpy()
    E_f = torch.nn.functional.normalize(F.embed(mod, tok, [ap_f[m["id"]] for m in fm]).float(), dim=1).numpy()
    items = [(m["source"], m["problem"], E_mo[k]) for k, m in enumerate(man)] + \
            [(m["source"], m["problem"], E_f[k]) for k, m in enumerate(fm)]
    by = collections.defaultdict(list)
    wt = collections.defaultdict(list)  # session weight of each model-only answer (model share / answers of that model)
    n_m = collections.Counter((m["source"], m["problem"]) for m in man)
    present = {m["source"][len("model_only:"):] for m in man}
    tot = sum(SESSION_UNITS[a] for a in present)
    for src, p, e in items:
        by[(src, p)].append(e)
        if src.startswith("model_only:"):
            by[("model_only:all", p)].append(e)
            wt[p].append(SESSION_UNITS[src[len("model_only:"):]] / tot / n_m[(src, p)])

    def within(src):
        out = {}
        for (s, p), es in by.items():
            if s == src and len(es) >= 2:
                M = np.stack(es) @ np.stack(es).T
                out[p] = float(M[np.triu_indices(len(es), 1)].mean())
        return out

    def within_mix():
        """pairwise mean over all model-only answers of a problem, pair weight = product of the answers' weights"""
        out = {}
        for p, ws in wt.items():
            if len(ws) < 2:
                continue
            X, w = np.stack(by[("model_only:all", p)]), np.array(ws)
            M, Wm = X @ X.T, np.outer(w, w)
            iu = np.triu_indices(len(w), 1)
            out[p] = float((M[iu] * Wm[iu]).sum() / Wm[iu].sum())
        return out

    def cross_mix(a):
        out = {}
        for p, ws in wt.items():
            if (a, p) in by:
                w = np.array(ws)
                out[p] = float(((np.stack(by[(a, p)]) @ np.stack(by[("model_only:all", p)]).T).mean(0) * w).sum() / w.sum())
        return out

    def cross(a, b):
        out = {}
        for p in {p for (s, p), es in by.items() if s == a and es} & {p for (s, p), es in by.items() if s == b and es}:
            out[p] = float((np.stack(by[(a, p)]) @ np.stack(by[(b, p)]).T).mean())
        return out
    # pre-AI CodeNet, C++ pairs of the release table (same measure, same preprocessing)
    rel = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("work/release_data")
    it = {r["item"]: r for r in csv.DictReader(open(rel / "field_items.csv", encoding="utf-8"))
          if r["group"] == "CodeNet" and r["lang"] == "cpp"}
    cn = collections.defaultdict(list)
    with gzip.open(rel / "field_pairs.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["item_a"] in it and r["item_b"] in it:
                cn[it[r["item_a"]]["problem"]].append(float(r["similarity"]))
    y_cn = [float(np.mean(v)) for v in cn.values()]
    groups = ["model_only:mix", "model_only:all"] + [f"model_only:{a}" for a in MODELS] + ["PCK2026_AI_answer", "PCK2026_submission"]
    res = dict(answers_without_code=dict(nocode), items={g: sum(len(by[(g, p)]) for p in PROBLEMS.values()) for g in groups},
               problem_means={}, vs_codenet={}, paired={})
    W = {g: within(g) for g in groups if g != "model_only:mix"}
    W["model_only:mix"] = within_mix()
    res["items"]["model_only:mix"] = res["items"]["model_only:all"]
    res["session_weights"] = {a: SESSION_UNITS[a] / tot for a in sorted(present)}
    for g in groups:
        if W[g]:
            res["problem_means"][g] = dict(problems=len(W[g]), median=SL.rd(np.median(list(W[g].values()))))
            res["vs_codenet"][g] = SL.two_group(list(W[g].values()), y_cn)

    def paired(a, b):
        ps = sorted(set(a) & set(b))
        d = [a[p] - b[p] for p in ps]
        return dict(problems=len(ps), median_difference=SL.rd(np.median(d)), ci95=SL.boot_median(d),
                    signflip_p=SL.signflip(d), higher=sum(x > 0 for x in d))
    mo = W["model_only:mix"]
    res["paired"]["submissions_minus_model_only"] = paired(W["PCK2026_submission"], mo)
    res["paired"]["answers_in_hand_minus_model_only"] = paired(W["PCK2026_AI_answer"], mo)
    res["paired"]["submission_to_model_only_minus_submission_to_submission"] = paired(
        cross_mix("PCK2026_submission"), W["PCK2026_submission"])
    for a in present:
        res["paired"][f"submission_to_{a}_minus_submission_to_submission"] = paired(
            cross("PCK2026_submission", f"model_only:{a}"), W["PCK2026_submission"])
    res["cross_means"] = {k: SL.rd(np.median(list(v.values()))) for k, v in {
        "submission_x_model_only_mix": cross_mix("PCK2026_submission"),
        "answer_x_model_only_mix": cross_mix("PCK2026_AI_answer"),
        **{f"submission_x_{a}": cross("PCK2026_submission", f"model_only:{a}") for a in present}}.items()}
    res["note"] = ("Measure #1, C++ only. model_only:mix weights each model by its share of the session's dominant-alias units "
                   "(gpt-4o 162, Haiku 4.5 32, Gemini Flash-Lite 8; renormalized over the models sampled). Problem mean = mean pairwise cosine within a group and problem. vs_codenet: "
                   "median over problems minus the CodeNet median (C++ pairs of the release table), problem bootstrap and "
                   "permutation p. paired: per-problem differences on the 13 session problems, sign-flip p.")
    if verd is not None:
        res["note"] += " Correct answers only (AOJ tests passed)."
        res["answers_per_model"] = dict(collections.Counter(m["source"] for m in man))
    OUT.mkdir(parents=True, exist_ok=True)
    if SUBSET:
        res["note"] += " Problems restricted to " + ",".join(SUBSET) + "."
    (OUT / f"summary{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "sample":
        sample(sys.argv[2], int(sys.argv[3]))
    else:
        analyze()
