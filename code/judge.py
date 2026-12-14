"""Local judge: compile and run C, C++ and Java programs against AOJ test data, AOJ-style verdicts.

Linux only (tested on WSL Ubuntu-22.04), standard library only.
Every verdict compared in the paper must come from one machine running this judge.

Sandbox (no root needed): each run is in a fresh temp dir, in its own process group, without network
(`unshare -rn`), with CPU-time, address-space (C/C++) or heap (-Xmx, Java), file-size and wall-clock limits.
Verdicts, AOJ order: CE, then per test in serial order the first of TLE / MLE / RE / OLE / WA / PE;
otherwise AC. Output check: exact match, or equal after trimming trailing spaces per line and trailing
blank lines -> AC; equal as whitespace-separated tokens -> PE; else WA. Optional float tolerance.

  python3 code/judge.py <lang C|C++|Java> <source file> <cases dir> <time limit s> <memory MB>
"""
from __future__ import annotations

import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

COMPILE = {
    "C": ("main.c", ["gcc", "-O2", "-std=gnu11", "-w", "-o", "main", "main.c", "-lm"], ["./main"]),
    "C++": ("main.cpp", ["g++", "-O2", "-std=gnu++17", "-w", "-o", "main", "main.cpp"], ["./main"]),
    "Java": ("Main.java", ["javac", "-encoding", "UTF-8", "-nowarn", "Main.java"], None),
}
OUTPUT_LIMIT = 256 * 1024 * 1024
COMPILE_SECONDS = 60
UNSHARE = ["unshare", "-rn"] if shutil.which("unshare") else []


def _limits(cpu_s: int, mem_bytes: int | None):
    def apply():
        os.setsid()
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
        resource.setrlimit(resource.RLIMIT_FSIZE, (OUTPUT_LIMIT, OUTPUT_LIMIT))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if mem_bytes:
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY)
                           if mem_bytes is None else (min(mem_bytes, 1 << 30), min(mem_bytes, 1 << 30)))
    return apply


def compile_source(lang: str, code: str, work: Path):
    fname, cmd, _ = COMPILE[lang]
    (work / fname).write_text(code, encoding="utf-8", errors="replace")
    try:
        p = subprocess.run(cmd, cwd=work, capture_output=True, timeout=COMPILE_SECONDS)
    except subprocess.TimeoutExpired:
        return False, "compile timeout"
    return p.returncode == 0, p.stderr.decode("utf-8", "replace")[-2000:]


def run_case(lang, work: Path, inp: Path, tl: float, ml_mb: int):
    """Run once; return (status, cpu_seconds, max_rss_mb, output_bytes)."""
    if lang == "Java":
        cmd = ["java", f"-Xmx{ml_mb}m", "-Xss64m", "-XX:+UseSerialGC", "-XX:TieredStopAtLevel=4", "Main"]
        mem = None
    else:
        cmd = COMPILE[lang][2]
        mem = (ml_mb + 16) * 1024 * 1024
    out_path = work / "out.txt"
    cpu_cap = int(tl) + 2
    t0 = time.monotonic()
    with inp.open("rb") as fin, out_path.open("wb") as fout:
        proc = subprocess.Popen(UNSHARE + cmd, cwd=work, stdin=fin, stdout=fout, stderr=subprocess.DEVNULL,
                                preexec_fn=_limits(cpu_cap, mem))
        wall = max(3 * tl, tl + 2)
        status, ru = None, None
        while True:
            pid, st, ru = os.wait4(proc.pid, os.WNOHANG)
            if pid:
                break
            if time.monotonic() - t0 > wall:
                os.killpg(proc.pid, signal.SIGKILL)
                pid, st, ru = os.wait4(proc.pid, 0)
                status = "TLE"
                break
            time.sleep(0.002)
        proc.returncode = os.waitstatus_to_exitcode(st)
    cpu = ru.ru_utime + ru.ru_stime
    rss_mb = ru.ru_maxrss / 1024
    size = out_path.stat().st_size
    if status is None:
        sig = -proc.returncode if proc.returncode < 0 else 0
        if sig in (signal.SIGXCPU, signal.SIGKILL) or cpu > tl:
            status = "TLE" if cpu > tl or sig == signal.SIGXCPU else "RE"
        elif sig == signal.SIGXFSZ or size >= OUTPUT_LIMIT:
            status = "OLE"
        elif rss_mb > ml_mb:
            status = "MLE"
        elif proc.returncode != 0:
            status = "RE"
        else:
            status = "OK"
    if status == "RE" and rss_mb > 0.9 * ml_mb:
        status = "MLE"
    return status, round(cpu, 3), round(rss_mb, 1), size


def _floats_equal(a: list[str], b: list[str], eps: float) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        try:
            fx, fy = float(x), float(y)
        except ValueError:
            return False
        if abs(fx - fy) > eps * max(1.0, abs(fy)):
            return False
    return True


def compare(got: bytes, want: bytes, float_eps: float | None = None) -> str:
    if got == want:
        return "AC"
    def trim(b):
        lines = [l.rstrip() for l in b.decode("utf-8", "replace").split("\n")]
        while lines and not lines[-1]:
            lines.pop()
        return lines
    if trim(got) == trim(want):
        return "AC"
    tg, tw = got.split(), want.split()
    if tg == tw:
        return "PE"
    if float_eps is not None and _floats_equal([t.decode() for t in tg], [t.decode() for t in tw], float_eps):
        return "AC"
    return "WA"


def cases(case_dir: Path):
    ins = sorted(case_dir.glob("*.in"), key=lambda p: int(p.stem))
    return [(i, i.with_suffix(".out")) for i in ins if i.with_suffix(".out").exists()]


def judge(lang: str, code: str, case_dir: Path, tl: float, ml_mb: int, float_eps: float | None = None,
          stop_at_first: bool = True) -> dict:
    work = Path(tempfile.mkdtemp(prefix="sj_"))
    try:
        ok, err = compile_source(lang, code, work)
        if not ok:
            return dict(verdict="CE", tests=[], max_cpu=0.0, compile_error=err)
        res, verdict = [], "AC"
        for inp, out in cases(case_dir):
            st, cpu, rss, size = run_case(lang, work, inp, tl, ml_mb)
            if st == "OK":
                st = compare((work / "out.txt").read_bytes(), out.read_bytes(), float_eps)
            res.append(dict(case=int(inp.stem), status=st, cpu=cpu, rss_mb=rss))
            if st != "AC":
                if verdict == "AC":
                    verdict = st
                if stop_at_first:
                    break
        return dict(verdict=verdict, tests=res, max_cpu=max((r["cpu"] for r in res), default=0.0),
                    passed=sum(r["status"] == "AC" for r in res), n_cases=len(cases(case_dir)))
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    lang, src, cdir, tl, ml = sys.argv[1:6]
    print(json.dumps(judge(lang, Path(src).read_text(encoding="utf-8", errors="replace"), Path(cdir),
                           float(tl), int(ml)), indent=1))
