"""compiled views: are AI-assisted solutions also alike after compilation?

Same 994 solutions as code/gpu_pilot.py. Each is compiled, never executed:
  * C / C++: gcc / g++ -O2 -c in WSL (Ubuntu-22.04), then objdump -d -C -> instruction mnemonics
    of the programmer's own functions (standard-library template instances are dropped, since they
    are shared library code, not the solver's logic).
  * Java: javac -proc:none (file named after the public class), then javap -c -p -> JVM opcodes of all classes.
Similarity of two programs of the same language, from their opcode streams:
  * tfidf: cosine of TF-IDF vectors over opcode 1-3-grams (fitted on all streams of the language)
  * ncd:   1 - normalised compression distance (lzma) of the opcode streams
Per problem: mean similarity over same-language pairs; PCK 2026 vs CodeNet with a problem-level
permutation test. Compile failures are counted and reported per corpus.

Sources, objects and opcode streams stay in the local work directory (SC_WORK), outside the repository.
Aggregates only -> results/compiled/.

Stages (CPU-bound; run gently when the machine is free):
  python -I code/compiled.py compile   # idle priority; WSL side under nice -n 19
  python -I code/compiled.py analyse
"""
from __future__ import annotations

import collections
import ctypes
import json
import lzma
import os
import re
import shutil
import statistics as st
import subprocess
import sys
from pathlib import Path

if sys.platform == "win32":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)  # idle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_pilot as P  # noqa: E402  (data loader; also idle priority and one thread)
import style_check as S  # noqa: E402  (permutation test)

WORK = Path(os.environ.get("SC_WORK", "work/compiled"))
OUT = P.ROOT / "results" / "compiled"
JOBS = int(os.environ.get("SC_JOBS", "2"))
DISTRO = "Ubuntu-22.04"
MNEM = re.compile(r"^\s*[0-9a-f]+:\s+([a-z][a-z0-9.]*)", re.M)
FUNC = re.compile(r"^[0-9a-f]+ <(.+?)>:\n(.*?)(?=^[0-9a-f]+ <|\Z)", re.M | re.S)
# a library function: its name (the part before the argument list) is in std / __gnu_cxx, or it
# is compiler-generated static initialisation; user functions taking std:: arguments are kept
_LIBNAME = re.compile(r"std::|__gnu_cxx::|__cxxabi|_GLOBAL__|__static_initialization|__tcf_")


class LIB:
    @staticmethod
    def match(name: str) -> bool:
        return bool(_LIBNAME.search(name.split("(", 1)[0]))
PUBLIC_CLASS = re.compile(r"public\s+(?:final\s+|abstract\s+)*class\s+([A-Za-z_]\w*)")
JOP = re.compile(r"^\s*\d+:\s+([a-z_0-9]+)", re.M)


def wsl_path(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    return "/mnt/" + s[0].lower() + s[2:]


def prepare(items):
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    manifest = []
    for i, (src, prob, lang, code) in enumerate(items):
        d = WORK / f"{i:04d}"
        d.mkdir()
        name = {"C": "a.c", "C++": "a.cpp", "Java": "Main.java"}[lang]
        if lang == "Java":  # javac needs the file named after the public class
            mc = PUBLIC_CLASS.search(code)
            name = (mc.group(1) if mc else "Main") + ".java"
        (d / name).write_text(code, encoding="utf-8", errors="ignore")
        manifest.append(dict(i=i, source=src, problem=prob, lang=lang, file=name))
    (WORK / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def compile_all():
    items = P.load()
    manifest = prepare(items)
    # C / C++ in WSL, low priority, JOBS in parallel; mnemonics written next to each source
    script = WORK / "build.sh"
    script.write_text(
        "set -u\ncd \"$1\"\n"
        "build() { d=$1; f=$(ls \"$d\" | grep -E '^a\\.(c|cpp)$'); "
        "if [ \"$f\" = a.c ]; then gcc -O2 -w -c -x c \"$d/a.c\" -o \"$d/a.o\" 2>/dev/null; "
        "else g++ -O2 -w -std=gnu++17 -fpermissive -c \"$d/a.cpp\" -o \"$d/a.o\" 2>/dev/null; fi; "
        "if [ -f \"$d/a.o\" ]; then objdump -d -C --no-show-raw-insn \"$d/a.o\" > \"$d/asm.txt\"; fi; }\n"
        "export -f build\n"
        f"ls -d [0-9]* | while read d; do [ -f \"$d/a.c\" ] || [ -f \"$d/a.cpp\" ] && echo $d; done | "
        f"nice -n 19 xargs -P {JOBS} -I{{}} bash -c 'build {{}}'\n",
        encoding="utf-8", newline="\n")
    P.log("C/C++ compile start")
    subprocess.run(["wsl", "-d", DISTRO, "--", "bash", wsl_path(script), wsl_path(WORK)], check=False)
    P.log("Java compile start")
    for m in manifest:
        if m["lang"] != "Java":
            continue
        d = WORK / f"{m['i']:04d}"
        r = subprocess.run(["javac", "-proc:none", "-nowarn", "-encoding", "UTF-8", "-d", str(d / "cls"),
                            str(d / m["file"])], capture_output=True)
        if r.returncode == 0:
            classes = sorted((d / "cls").rglob("*.class"))
            out = subprocess.run(["javap", "-c", "-p", *map(str, classes)], capture_output=True, text=True)
            (d / "asm.txt").write_text(out.stdout, encoding="utf-8")
    P.log("compile done")


def stream(m):
    f = WORK / f"{m['i']:04d}" / "asm.txt"
    if not f.exists():
        return None
    t = f.read_text(encoding="utf-8", errors="ignore")
    if m["lang"] == "Java":
        ops = JOP.findall(t)
    else:  # machine code of the programmer's own functions only, not library template instances
        ops = []
        for name, body in FUNC.findall(t):
            if not LIB.match(name):
                ops += MNEM.findall(body)
    return ops or None


def ncd_sim(a: bytes, b: bytes, ca: int, cb: int) -> float:
    cab = len(lzma.compress(a + b"\n" + b, preset=6))
    return 1 - (cab - min(ca, cb)) / max(ca, cb)


def analyse():
    from sklearn.feature_extraction.text import TfidfVectorizer
    manifest = json.loads((WORK / "manifest.json").read_text(encoding="utf-8"))
    ops = {m["i"]: stream(m) for m in manifest}
    fail = collections.Counter((m["source"], m["lang"], ops[m["i"]] is None) for m in manifest)
    ok = [m for m in manifest if ops[m["i"]]]
    vec = {}
    for lang in ("C", "C++", "Java"):
        L = [m for m in ok if m["lang"] == lang]
        if L:
            tv = TfidfVectorizer(ngram_range=(1, 3), token_pattern=r"\S+", sublinear_tf=True)
            X = tv.fit_transform(" ".join(ops[m["i"]]) for m in L)
            for m, row in zip(L, X):
                vec[m["i"]] = row
    blobs = {i: " ".join(o).encode() for i, o in ops.items() if o}
    clen = {i: len(lzma.compress(b, preset=6)) for i, b in blobs.items()}
    groups = collections.defaultdict(list)
    for m in ok:
        groups[(m["source"], m["problem"])].append(m)
    per = []
    for (src, prob), ms in sorted(groups.items()):
        tf, nc = [], []
        for a in range(len(ms)):
            for b in range(a + 1, len(ms)):
                if ms[a]["lang"] != ms[b]["lang"]:
                    continue
                i, j = ms[a]["i"], ms[b]["i"]
                tf.append(float((vec[i] @ vec[j].T).toarray()[0, 0]))
                nc.append(ncd_sim(blobs[i], blobs[j], clen[i], clen[j]))
        if tf:
            per.append(dict(source=src, problem=prob, compiled=len(ms), pairs=len(tf),
                            tfidf=round(st.mean(tf), 4), ncd=round(st.mean(nc), 4)))
    res = {}
    for k in ("tfidf", "ncd"):
        a = [r[k] for r in per if r["source"] == "PCK2026_AI"]
        b = [r[k] for r in per if r["source"] != "PCK2026_AI"]
        d, p = S.perm_p(a, b)
        res[k] = dict(pck_median=round(st.median(a), 4), codenet_median=round(st.median(b), 4), diff=d, perm_p=p,
                      pck_problems=len(a), codenet_problems=len(b), pck_above_codenet_max=sum(x > max(b) for x in a))
    OUT.mkdir(parents=True, exist_ok=True)
    out = dict(results=res,
               compile_failures=[dict(source=s, lang=l, failed=f, n=n) for (s, l, f), n in sorted(fail.items())],
               note=("gcc/g++ -O2 machine-code mnemonics (objdump) and javac/javap JVM opcodes; same-language pairs; "
                     "permutation over problems, 20,000 shuffles. Aggregates only."))
    with open(OUT / "per_problem.csv", "w", encoding="utf-8", newline="") as fh:
        import csv
        w = csv.DictWriter(fh, fieldnames=list(per[0]))
        w.writeheader()
        w.writerows(per)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"compile": compile_all, "analyse": analyse}[sys.argv[1]]()
