"""human audit of the LLM algorithm labels of the AOJ (CodeNet) sample. Standard library only.

  build   draws a fixed random sample of programs from the problems that enter the strict within-problem contrast
          (at least one same-algorithm and one different-algorithm pair under the adjudicated LLM labels) and writes a
          self-contained, blind HTML labelling sheet (the LLM labels are not in it) to datasets/label_audit/.
  score   reads the returned sheet export (JSON) and writes agreement with the adjudicated LLM labels:
          program level (identical paradigm+technique sets; per-field Jaccard) and pair level (same / partial /
          different classes within a problem; Cohen's kappa), plus the human labels for the AUC rerun.

The sheet contains public CodeNet AOJ code and problem statements, so it stays in the git-ignored datasets/ folder
(CodeNet code is not redistributed). Only the aggregate agreement goes to
results/algorithm_discrimination/codenet_human_audit.json.

  python -I code/label_audit.py build
  python -I code/label_audit.py score datasets/label_audit/returned/<export>.json
Environment: SC_ALGO_CODENET (folder with sample_code.json and labels_adjudicated.json; default
datasets/algo_codenet), SC_CODENET_DESC (CodeNet problem_descriptions folder).
"""
from __future__ import annotations

import collections
import html
import json
import os
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODED = Path(os.environ.get("SC_ALGO_CODENET", ROOT / "datasets" / "algo_codenet"))
DESC = Path(os.environ.get("SC_CODENET_DESC", "Project_CodeNet/problem_descriptions"))
AUDIT = ROOT / "datasets" / "label_audit"
OUT = ROOT / "results" / "algorithm_discrimination"
SEED = 20261201
N_TARGET = 60

PARADIGMS = ("greedy constructive dynamic_programming brute_force simulation two_phase bitmasking divide_and_conquer "
             "memoization backtracking meet_in_the_middle randomized branch_and_bound").split()
TECHNIQUES = ("dfs bfs binary_search dp_1d dp_2d knapsack_dp interval_dp bitmask_dp digit_dp tree_dp probability_dp "
              "two_pointers sliding_window prefix_sum difference_array sweep_line coordinate_compression sorting "
              "modular_arithmetic gcd sieve prime_factorization number_theory_general combinatorics "
              "matrix_exponentiation shortest_path dijkstra floyd_warshall bellman_ford kruskal prim mst "
              "topological_sort scc lca binary_lifting union_find segment_tree fenwick_tree lazy_propagation "
              "sparse_table sqrt_decomposition hashing kmp z_function trie suffix_array convex_hull line_intersection "
              "ternary_search flood_fill euler_tour bridge_finding backtracking_search string_parsing big_integer "
              "geometry_formula").split()


def sig(lab):
    return tuple(sorted(lab.get("paradigm") or [])), tuple(sorted(lab.get("technique") or []))


def cls(sa, sb):
    if sa == sb:
        return "same"
    if not set(sa[0]) & set(sb[0]) and not set(sa[1]) & set(sb[1]):
        return "different"
    return "partial"


def kappa(a, b):
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def load():
    code = json.loads((CODED / "sample_code.json").read_text(encoding="utf-8"))
    lab = json.loads((CODED / "labels_adjudicated.json").read_text(encoding="utf-8"))
    return code, lab


def strict_problems(code, lab):
    by = collections.defaultdict(list)
    for k in sorted(lab):
        by[code[k]["problem"]].append(k)
    ok = []
    for p, ks in sorted(by.items()):
        c = {cls(sig(lab[a]), sig(lab[b])) for i, a in enumerate(ks) for b in ks[i + 1:]}
        if {"same", "different"} <= c:
            ok.append(p)
    return ok, by


def aoj_id(p):
    return p[2:] if p.startswith("p0") else p[1:]


def statement(p):
    f = DESC / f"{p}.html"
    if not f.exists():
        return f"<p>Statement not found locally ({p}).</p>"
    t = f.read_text(encoding="utf-8", errors="replace")
    t = re.sub(r"(?is)<script.*?</script>", "", t)
    return t


# ------------------------------------------------------------------ build
def build():
    code, lab = load()
    probs, by = strict_problems(code, lab)
    rng = random.Random(SEED)
    base, extra = divmod(N_TARGET, len(probs))
    sizes = {p: base + (1 if i < extra else 0) for i, p in enumerate(rng.sample(probs, len(probs)))}
    items = []
    for p in probs:
        ks = rng.sample(by[p], min(sizes[p], len(by[p])))
        rng.shuffle(ks)
        items += [dict(id=k, problem=p, aoj=aoj_id(p), code=code[k]["code"]) for k in ks]
    AUDIT.mkdir(parents=True, exist_ok=True)
    (AUDIT / "returned").mkdir(exist_ok=True)
    sample = dict(seed=SEED, problems=probs, sizes={p: sum(i["problem"] == p for i in items) for p in probs},
                  programs=[i["id"] for i in items])
    (AUDIT / "sample.json").write_text(json.dumps(sample, indent=1), encoding="utf-8")
    payload = dict(items=items, statements={p: statement(p) for p in probs},
                   paradigms=PARADIGMS, techniques=TECHNIQUES, seed=SEED)
    data = json.dumps(payload).replace("</", "<\\/")
    (AUDIT / "audit_sheet.html").write_text(PAGE.replace("__DATA__", data), encoding="utf-8")
    print(f"{len(items)} programs from {len(probs)} problems -> {AUDIT / 'audit_sheet.html'}")
    print("sizes", sample["sizes"])


# ------------------------------------------------------------------ score
def jacc(a, b):
    a, b = set(a), set(b)
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def score(path):
    code, lab = load()
    sample = json.loads((AUDIT / "sample.json").read_text(encoding="utf-8"))
    ret = json.loads(Path(path).read_text(encoding="utf-8"))
    hum = {k: v for k, v in ret["labels"].items() if v.get("done")}
    ids = [k for k in sample["programs"] if k in hum]
    same = [k for k in ids if sig(hum[k]) == sig(lab[k])]
    st = dict(coder=ret.get("coder", ""), blind=True, sample_programs=len(sample["programs"]), labelled=len(ids),
              uncertain=sum(bool(hum[k].get("uncertain")) for k in ids),
              identical_paradigm_technique=len(same),
              identical_share=round(len(same) / len(ids), 3) if ids else None,
              identical_paradigm=sum(sig(hum[k])[0] == sig(lab[k])[0] for k in ids),
              identical_technique=sum(sig(hum[k])[1] == sig(lab[k])[1] for k in ids),
              mean_jaccard_paradigm=round(sum(jacc(sig(hum[k])[0], sig(lab[k])[0]) for k in ids) / len(ids), 3) if ids else None,
              mean_jaccard_technique=round(sum(jacc(sig(hum[k])[1], sig(lab[k])[1]) for k in ids) / len(ids), 3) if ids else None)
    by = collections.defaultdict(list)
    for k in ids:
        by[code[k]["problem"]].append(k)
    ph, pl = [], []
    for ks in by.values():
        for i, a in enumerate(ks):
            for b in ks[i + 1:]:
                ph.append(cls(sig(hum[a]), sig(hum[b])))
                pl.append(cls(sig(lab[a]), sig(lab[b])))
    if ph:
        st.update(pairs=len(ph), pair_class_agreement=round(sum(x == y for x, y in zip(ph, pl)) / len(ph), 3),
                  pair_class_kappa=round(kappa(ph, pl), 3),
                  same_vs_not_kappa=round(kappa([x == "same" for x in ph], [y == "same" for y in pl]), 3),
                  pair_classes_human=dict(collections.Counter(ph)), pair_classes_llm=dict(collections.Counter(pl)))
    st["note"] = ("Human coder labelled blind to the LLM labels (the sheet contains no LLM label). Reference: the "
                  "adjudicated LLM labels. Sample: fixed seed, programs of the problems in the strict contrast.")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "codenet_human_audit.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
    (AUDIT / "human_labels.json").write_text(json.dumps({k: hum[k] for k in ids}, indent=1), encoding="utf-8")
    print(json.dumps(st, indent=1))


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Algorithm Label Audit</title>
<style>
:root{--bg:#fafaf8;--panel:#fff;--ink:#1d1d1b;--mute:#6b6b66;--line:#e2e1dc;--acc:#1f5fa8;--accbg:#e8f0fa;--warn:#a8551f;--ok:#2e7d4f}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#161615;--panel:#1f1f1d;--ink:#ecebe6;--mute:#9b9a94;--line:#34332f;--acc:#7fb0ea;--accbg:#22303f;--warn:#e0a070;--ok:#7cc79a}}
:root[data-theme="dark"]{--bg:#161615;--panel:#1f1f1d;--ink:#ecebe6;--mute:#9b9a94;--line:#34332f;--acc:#7fb0ea;--accbg:#22303f;--warn:#e0a070;--ok:#7cc79a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--panel);border-bottom:1px solid var(--line);padding:8px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header h1{font-size:15px;margin:0 8px 0 0}header input{padding:4px 6px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink)}
button{font:inherit;padding:5px 10px;border-radius:6px;border:1px solid var(--line);background:var(--panel);color:var(--ink);cursor:pointer}
button.primary{background:var(--acc);border-color:var(--acc);color:#fff}button:disabled{opacity:.4;cursor:default}
.bar{flex:1;min-width:120px;height:6px;background:var(--line);border-radius:3px;overflow:hidden}.bar i{display:block;height:100%;background:var(--ok)}
main{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:12px;padding:12px 16px}
@media (max-width:900px){main{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 12px;min-width:0}
.meta{color:var(--mute);font-size:12px;margin-bottom:6px}
pre{margin:0;max-height:62vh;overflow:auto;font:12.5px/1.45 ui-monospace,Consolas,monospace;counter-reset:l}
pre span{display:block;white-space:pre}pre span::before{counter-increment:l;content:counter(l);display:inline-block;width:3em;color:var(--mute);text-align:right;margin-right:1em;user-select:none}
details{margin-top:8px}summary{cursor:pointer;color:var(--acc)}iframe{width:100%;height:38vh;border:1px solid var(--line);border-radius:6px;background:#fff}
h3{font-size:13px;margin:10px 0 6px}.chips{display:flex;flex-wrap:wrap;gap:5px}
.chip{padding:3px 8px;border:1px solid var(--line);border-radius:12px;cursor:pointer;font-size:12.5px;user-select:none;background:var(--bg)}
.chip.on{background:var(--accbg);border-color:var(--acc);color:var(--acc);font-weight:600}
.tech{max-height:30vh;overflow:auto;padding:2px}input.search,input.other,textarea{width:100%;padding:5px 7px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);font:inherit}
textarea{height:52px;resize:vertical}.row{display:flex;gap:8px;align-items:center;margin-top:8px;flex-wrap:wrap}
.nav{display:flex;gap:6px;justify-content:space-between;margin-top:10px;flex-wrap:wrap}.status{font-size:12px;color:var(--mute)}
.rules{font-size:12.5px;color:var(--mute)}.rules li{margin:2px 0}.done{color:var(--ok);font-weight:600}
</style></head><body>
<header><h1>Algorithm label audit</h1>
<label>Coder <input id="coder" size="14" placeholder="your name"></label>
<div class="bar"><i id="prog"></i></div><span class="status" id="count"></span>
<button id="exp" class="primary">Export labels</button><label><button id="impb" type="button">Import</button><input id="imp" type="file" accept=".json" hidden></label>
</header>
<main>
<section class="card"><div class="meta" id="meta"></div><pre id="code"></pre>
<details id="stmtd"><summary>Problem statement</summary><iframe id="stmt" sandbox=""></iframe></details></section>
<section class="card">
<details><summary>Rules (from the codebook)</summary><ul class="rules">
<li>Label what the program <b>does</b> to compute the answer, not how it is written; ignore names, formatting, templates, I/O helpers and unused code.</li>
<li><b>paradigm</b>: overall strategy. constructive = direct formula or construction; simulation = follows the described process step by step; brute_force = tries all candidates; two_phase = two clearly separate algorithmic phases.</li>
<li><b>technique</b>: named techniques the solution relies on (may be empty). Add <i>sorting</i> only if it is essential to the method. Anything else: type it under "other".</li>
<li>Be consistent within a problem: the same method gets exactly the same lists. Use the smallest list that describes the method.</li>
<li>If you cannot tell, give your best reading and tick "uncertain". Do not run or compile the program.</li></ul></details>
<h3>Paradigm</h3><div class="chips" id="par"></div>
<h3>Technique</h3><input class="search" id="tsearch" placeholder="filter techniques"><div class="chips tech" id="tec"></div>
<div class="row"><input class="other" id="other" placeholder="other technique(s), comma separated"></div>
<h3>Note (optional)</h3><textarea id="note" placeholder="one sentence on how the program computes the answer"></textarea>
<div class="row"><label><input type="checkbox" id="unc"> uncertain</label><span class="status" id="saved"></span></div>
<div class="nav"><button id="prev">&larr; Previous</button><button id="skip">Next unlabelled</button><button id="next" class="primary">Save &amp; next &rarr;</button></div>
</section></main>
<script type="application/json" id="data">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);const KEY='label_audit_'+D.seed;
let S={coder:'',labels:{},pos:0};try{const s=JSON.parse(localStorage.getItem(KEY)||'null');if(s)S=s}catch(e){}
const $=id=>document.getElementById(id);const it=()=>D.items[S.pos];
function cur(){return S.labels[it().id]||{paradigm:[],technique:[],note:'',uncertain:false,done:false}}
function persist(){try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){}}
function chips(el,list,sel,field){el.innerHTML='';const q=field==='technique'?$('tsearch').value.trim().toLowerCase():'';
 list.filter(x=>!q||x.includes(q)||sel.includes(x)).forEach(x=>{const c=document.createElement('span');c.className='chip'+(sel.includes(x)?' on':'');c.textContent=x;
 c.onclick=()=>{const L=cur();const a=L[field];const i=a.indexOf(x);i<0?a.push(x):a.splice(i,1);S.labels[it().id]=L;L.done=false;persist();render(false)};el.appendChild(c)})}
function render(full=true){const x=it(),L=cur();
 $('meta').innerHTML=`Program ${S.pos+1} of ${D.items.length} &middot; <b>${x.id}</b> &middot; AOJ problem <a href="https://onlinejudge.u-aizu.ac.jp/problems/${x.aoj}" target="_blank" rel="noopener">${x.aoj}</a>`+(L.done?' &middot; <span class="done">labelled</span>':'');
 if(full){$('code').innerHTML=x.code.split('\n').map(l=>'<span>'+l.replace(/&/g,'&amp;').replace(/</g,'&lt;')+'</span>').join('');$('code').scrollTop=0;
  const prev=S.pos>0?D.items[S.pos-1].problem:null;$('stmt').srcdoc=D.statements[x.problem];if(prev!==x.problem)$('stmtd').open=true;
  const known=new Set(D.techniques);$('other').value=L.technique.filter(t=>!known.has(t)).map(t=>t.replace(/^other:/,'')).join(', ');$('note').value=L.note||'';$('unc').checked=!!L.uncertain}
 chips($('par'),D.paradigms,L.paradigm,'paradigm');chips($('tec'),D.techniques,L.technique,'technique');
 const n=D.items.filter(i=>(S.labels[i.id]||{}).done).length;$('count').textContent=`${n} / ${D.items.length} labelled`;$('prog').style.width=(100*n/D.items.length)+'%';
 $('prev').disabled=S.pos===0;$('coder').value=S.coder||''}
function save(){const L=cur();const known=new Set(D.techniques);
 const oth=$('other').value.split(',').map(s=>s.trim().toLowerCase().replace(/\s+/g,'_')).filter(Boolean).map(s=>'other:'+s.replace(/^other:/,''));
 L.technique=L.technique.filter(t=>known.has(t)).concat(oth);L.note=$('note').value.trim();L.uncertain=$('unc').checked;
 if(!L.paradigm.length){alert('Choose at least one paradigm.');return false}
 L.done=true;L.time=new Date().toISOString();S.labels[it().id]=L;persist();$('saved').textContent='saved';setTimeout(()=>$('saved').textContent='',1200);return true}
$('next').onclick=()=>{if(!save())return;if(S.pos<D.items.length-1){S.pos++;persist();render()}else{render();alert('Last program. Use "Export labels" to save the file.')}};
$('prev').onclick=()=>{if(S.pos>0){S.pos--;persist();render()}};
$('skip').onclick=()=>{const n=D.items.length;for(let k=1;k<=n;k++){const j=(S.pos+k)%n;if(!(S.labels[D.items[j].id]||{}).done){S.pos=j;persist();render();return}}alert('All programs are labelled.')};
$('tsearch').oninput=()=>render(false);$('coder').oninput=e=>{S.coder=e.target.value;persist()};
$('exp').onclick=()=>{const out={coder:S.coder,seed:D.seed,exported:new Date().toISOString(),labels:S.labels};
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:'application/json'}));
 a.download='label_audit_'+(S.coder||'coder').replace(/\W+/g,'_')+'.json';a.click()};
$('impb').onclick=()=>$('imp').click();
$('imp').onchange=e=>{const f=e.target.files[0];if(!f)return;f.text().then(t=>{const o=JSON.parse(t);S.labels=o.labels||{};S.coder=o.coder||S.coder;persist();render()})};
render();
</script></body></html>
"""

if __name__ == "__main__":
    {"build": lambda: build(), "score": lambda: score(sys.argv[2])}[sys.argv[1]]()
