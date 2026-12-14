"""Controlled calibration of the similarity measures (TOSEM v11; review: "within-problem validation is weak;
show how the measures respond to known convergence and to known non-convergence").

Material: the 100 validation-pool problems (pre-AI CodeNet AOJ C++, disjoint from training). Per problem, 21
solutions of distinct users form a group; one further solution of another user is the "shared answer". For
k = 0, 5, 10, 16, 21 of the 21 slots, the slot's program is replaced by:
  copy           the shared answer, identifiers renamed at random and layout changed (known convergence);
  copy_template  the same copy pasted below the slot owner's own code before main (includes, macros, helpers;
                 known convergence inside personal templates);
  template       the slot owner's own program with one shared contest template (macros, typedefs, unused
                 helpers) pasted on top (known non-convergence of the solution: only unused code is shared).
Group similarity = mean pair cosine (as the field set similarity). Reported per scenario, measure and k: median
over problems of S(k) - S(0). Measures: UniXcoder tuned / base x anonymised / anonymised-stripped (#1, #3, #5,
#7, no centring) and token TF-IDF x anonymised / anonymised-stripped (#9, #14).

  build (here, needs node for prune.mjs):  SC_FT_WORK=... python -I code/calibration.py build WORK
  score (GPU):                                 SC_FT_WORK=... python -I code/calibration.py score WORK
Programs and texts stay in WORK; aggregates only -> results/calibration/summary.json
"""
import collections
import json
import os
import random
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

FT_WORK = Path(os.environ["SC_FT_WORK"])
OUT = Path(__file__).resolve().parents[1] / "results" / "calibration"
N, KS, SEED = 21, (0, 5, 10, 16, 21), 2026
TEMPLATE = """#include <bits/stdc++.h>
using namespace std;
#define rep(i, n) for (int i = 0; i < (int)(n); i++)
#define all(v) (v).begin(), (v).end()
typedef long long ll;
typedef pair<int, int> pii;
const int INF = 1e9;
const ll MOD = 1000000007LL;
template <class T> bool chmin(T &a, const T &b) { if (b < a) { a = b; return true; } return false; }
template <class T> bool chmax(T &a, const T &b) { if (a < b) { a = b; return true; } return false; }
ll gcd_(ll a, ll b) { return b ? gcd_(b, a % b) : a; }
ll modpow(ll b, ll e, ll m) { ll r = 1; b %= m; while (e) { if (e & 1) r = r * b % m; b = b * b % m; e >>= 1; } return r; }
struct UnionFind {
vector<int> p;
UnionFind(int n) : p(n, -1) {}
int find(int x) { return p[x] < 0 ? x : p[x] = find(p[x]); }
bool unite(int a, int b) { a = find(a); b = find(b); if (a == b) return false; if (p[a] > p[b]) swap(a, b); p[a] += p[b]; p[b] = a; return true; }
};
"""
CPP_WORDS = set("""alignas alignof and asm auto bool break case catch char class const constexpr continue decltype default
delete do double else enum explicit extern false float for friend goto if inline int long mutable namespace new
noexcept not nullptr operator or private protected public register return short signed sizeof static struct switch
template this throw true try typedef typename union unsigned using virtual void volatile while main std include
define cin cout endl printf scanf puts getchar putchar string vector map set pair queue stack deque priority_queue
sort min max swap abs size push_back pop_back begin end first second insert erase find count empty clear front
back top push pop make_pair memset fill reverse unique lower_bound upper_bound accumulate iostream cstdio
bits stdc h cstring algorithm cmath sqrt pow fixed setprecision ios sync_with_stdio tie getline unordered_map
unordered_set greater less bitset emplace_back resize assign substr length""".split())
IDENT = re.compile(r"\b[A-Za-z_]\w*\b")


def restyle(code, rng):
    names = {}

    def sub(m):
        w = m.group(0)
        if w in CPP_WORDS:
            return w
        return names.setdefault(w, rng.choice("abcdefghxyz") + str(rng.randrange(10, 9999)))
    lines = [IDENT.sub(sub, l) if not l.lstrip().startswith("#") else l for l in code.splitlines()]
    ind = "    " if rng.random() < 0.5 else "\t"  # layout: indentation style, spacing after , and ;
    sp = rng.random() < 0.5
    return "\n".join(ind + (re.sub(r"\s*([,;])\s*", r"\1 ", l.strip()).rstrip() if sp and not l.lstrip().startswith("#")
                             else l.strip()) for l in lines)


def prefix_before_main(code):
    m = re.search(r"\bint\s+main\s*\(", code)
    return code[:m.start()] if m else ""


def build(work):
    import finetune as F
    import style_check as S
    man = json.loads((FT_WORK / "manifest.json").read_text(encoding="utf-8"))
    val = [m for m in man if m["study"] == "VAL" and m["lang"] == "cpp"]
    byp = collections.defaultdict(list)
    for m in val:
        byp[m["problem"]].append(m)
    rng = random.Random(SEED)
    (work / "in").mkdir(parents=True, exist_ok=True)
    out, design = [], {}

    def add(text, key):
        i = len(out)
        f = work / "in" / f"{i}.cpp"
        f.write_text(F.NONASCII.sub("?", S.nocomment(text)), encoding="utf-8")
        out.append(dict(id=i, lang="cpp", path=str(f).replace("\\", "/"), key=key))
        return i

    for p in sorted(byp):
        ms = byp[p][:]
        rng.shuffle(ms)
        seen, pick = set(), []
        for m in ms:
            if m["user"] not in seen:
                seen.add(m["user"])
                pick.append(m)
        if len(pick) < N + 1:
            continue
        code = [Path(m["path"]).read_text(encoding="utf-8") for m in pick[:N + 1]]
        shared = code[N]
        d = dict(orig=[], copy=[], copy_template=[], template=[])
        for s in range(N):
            d["orig"].append(add(code[s], f"{p}|orig|{s}"))
            d["copy"].append(add(restyle(shared, rng), f"{p}|copy|{s}"))
            d["copy_template"].append(add(prefix_before_main(code[s]) + "\n" + restyle(shared, rng), f"{p}|copy_template|{s}"))
            d["template"].append(add(TEMPLATE + "\n" + code[s], f"{p}|template|{s}"))
        design[p] = d
    (work / "manifest.json").write_text(json.dumps(out), encoding="utf-8")
    subprocess.run(["node", str(Path(__file__).with_name("prune.mjs")), str(work / "manifest.json"), str(work / "pruned")],
                   check=True, creationflags=0x40 if sys.platform == "win32" else 0)
    # anonymisation whitelist from pre-AI CodeNet only (the CodeNet items of the field comparison), as in the field views
    cn = [m for m in man if m["study"] == "C1" and m["source"] != "PCK2026_AI"]
    wl = S.whitelists([("CodeNet", None, {"c": "C", "cpp": "C++", "java": "Java"}[m["lang"]],
                        Path(m["path"]).read_text(encoding="utf-8")) for m in cn])["C++"]
    anon = S.make_anon(wl)
    texts = {m["id"]: [anon(Path(m["path"]).read_text(encoding="utf-8")),
                       anon((work / "pruned" / f"{m['id']}.cpp").read_text(encoding="utf-8"))] for m in out}
    (work / "texts.json").write_text(json.dumps(texts), encoding="utf-8")
    (work / "design.json").write_text(json.dumps(design), encoding="utf-8")
    print(len(design), "problems", len(out), "programs")


def score(work):
    import numpy as np
    import torch
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from transformers import AutoModel, AutoTokenizer
    import finetune as F
    texts = {int(k): v for k, v in json.loads((work / "texts.json").read_text(encoding="utf-8")).items()}
    design = json.loads((work / "design.json").read_text(encoding="utf-8"))
    ids = sorted(texts)
    row = {i: k for k, i in enumerate(ids)}
    E = {}
    tok_t, mod_t = AutoTokenizer.from_pretrained(FT_WORK / "tuned"), AutoModel.from_pretrained(FT_WORK / "tuned")
    for mo, (tok, mod) in (("tuned", (tok_t, mod_t)), ("base", F.load_base())):
        for vk, vn in ((0, "anon"), (1, "anon_stripped")):
            X = F.embed(mod, tok, [texts[i][vk] for i in ids])
            E[f"UniXcoder {mo} | {vn}"] = torch.nn.functional.normalize(X.float(), dim=1).numpy()
        mod.cpu()
        torch.cuda.empty_cache()
    for vk, vn in ((0, "anon"), (1, "anon_stripped")):
        tv = TfidfVectorizer(ngram_range=(1, 3), token_pattern=r"[A-Za-z_]\w*|\d+|\S", sublinear_tf=True,
                             lowercase=False, min_df=2, dtype="float32")
        Z = TruncatedSVD(256, random_state=SEED).fit_transform(tv.fit_transform(texts[i][vk] for i in ids))
        E[f"token TF-IDF | {vn}"] = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    num = {"UniXcoder tuned | anon_stripped": 1, "UniXcoder tuned | anon": 3, "UniXcoder base | anon_stripped": 5,
           "UniXcoder base | anon": 7, "token TF-IDF | anon": 9, "token TF-IDF | anon_stripped": 14}
    res = {}
    for name, X in E.items():
        r = {}
        for scen in ("copy", "copy_template", "template"):
            per_k = collections.defaultdict(list)
            base_s = []
            for p, d in design.items():
                def S_of(k):
                    idx = [row[i] for i in d[scen][:k] + d["orig"][k:]]
                    G = X[idx] @ X[idx].T
                    return float(G[np.triu_indices(len(idx), 1)].mean())
                s0 = S_of(0)
                base_s.append(s0)
                for k in KS[1:]:
                    per_k[k].append(S_of(k) - s0)
            r[scen] = {f"k{k}": round(st.median(v), 4) for k, v in per_k.items()}
        r["S0_median"] = round(st.median(base_s), 4)
        r["template_over_copy_at_k21"] = round(r["template"]["k21"] / r["copy"]["k21"], 3)
        res[f"#{num[name]} {name}"] = r
        print(name, json.dumps(r), flush=True)
    out = dict(results=res, problems=len(design), group_size=N, levels=list(KS),
               note=("median over problems of S(k) - S(0); copy = shared answer renamed and reformatted; "
                     "copy_template = copy below the slot owner's own pre-main code; template = owner's program with "
                     "one shared unused contest template on top. No centring. Aggregates only."))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"build": build, "score": score}[sys.argv[1]](Path(sys.argv[2]))
