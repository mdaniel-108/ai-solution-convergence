"""extract accepted C/C++ AOJ (AIZU) submissions from the full Project CodeNet archive into SQLite.

Reads Project_CodeNet.tar.gz once as a stream (idle priority, one core) and keeps
only files whose submission is AIZU, Accepted, language C or C++ (CodeNet metadata). Code and metadata go
to SC_CODENET_DB (default work/codenet_aoj_cpp.sqlite), outside the repository. CodeNet is pre-AI
(2009 to 2020-08-20). A count summary (no code) is printed.

  python -I code/codenet_extract.py
"""
from __future__ import annotations

import csv
import ctypes
import os
import sqlite3
import sys
import tarfile
import time
from pathlib import Path

if sys.platform == "win32":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)  # idle

CN = Path(os.environ.get("SC_CODENET", "Project_CodeNet")) / "metadata"
TAR = Path(os.environ.get("SC_CODENET_TAR", "Project_CodeNet.tar.gz"))
DB = Path(os.environ.get("SC_CODENET_DB", "work/codenet_aoj_cpp.sqlite"))
LANGS = {"C", "C++"}


def wanted():
    aizu = [r["id"] for r in csv.DictReader(open(CN / "problem_list.csv", encoding="utf-8")) if r["dataset"] == "AIZU"]
    keep = {}
    for p in aizu:
        f = CN / f"{p}.csv"
        if not f.exists():
            continue
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if r["status"] == "Accepted" and r["language"] in LANGS:
                keep[r["submission_id"]] = (r["problem_id"], r["user_id"], int(r["date"]), r["language"],
                                            r["original_language"], int(r["code_size"] or 0), r["accuracy"])
    return aizu, keep


def main():
    t0 = time.time()
    aizu, keep = wanted()
    print(time.strftime("%H:%M:%S"), "AIZU problems", len(aizu), "accepted C/C++ submissions in metadata", len(keep), flush=True)
    DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB)
    db.execute("create table if not exists code (submission_id text primary key, problem_id text, user_id text, "
               "date integer, language text, original_language text, code_size integer, accuracy text, code text)")
    have = {r[0] for r in db.execute("select submission_id from code")}
    n = added = 0
    with tarfile.open(TAR, "r|gz") as t:
        for m in t:
            if not m.isfile() or "/data/" not in m.name:
                continue
            parts = m.name.split("/")  # Project_CodeNet/data/pXXXXX/<lang>/<sid>.<ext>
            if len(parts) != 5 or parts[3] not in LANGS:
                continue
            sid = parts[4].rsplit(".", 1)[0]
            n += 1
            if sid not in keep or sid in have:
                continue
            code = t.extractfile(m).read().decode("utf-8", errors="replace")
            db.execute("insert or ignore into code values (?,?,?,?,?,?,?,?,?)", (sid, *keep[sid], code))
            added += 1
            if added % 20000 == 0:
                db.commit()
                print(time.strftime("%H:%M:%S"), "added", added, "scanned C/C++ files", n, flush=True)
    db.commit()
    db.execute("create index if not exists ix_problem on code(problem_id)")
    db.commit()
    total = db.execute("select count(*), count(distinct problem_id), min(date), max(date) from code").fetchone()
    print(time.strftime("%H:%M:%S"), f"done in {time.time() - t0:.0f}s; rows, problems, min date, max date:", total, flush=True)


if __name__ == "__main__":
    main()
