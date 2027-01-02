#!/usr/bin/env python3
"""Make the second goinfer arm of a bench-peer-suite result gradable (registration.md, "Grading").

  split_arms.py <suite out dir> <new dir> [--headline q4k] [--second int4]

repotool bench-peer-grade pairs only the engine "goinfer" with the peers, so it grades the headline arm and passes over
"goinfer_old". This writes a copy of decode.json and prefill.json in which the second arm is "goinfer" and the headline arm is
gone; the peers' runs are the same ones, so both arms are graded against one set of peer readings. The input is not changed.
It exits 1, writing nothing, when an arm loaded another quant than the one registered for it, or when there is no second arm.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

HEAD, SECOND = "goinfer", "goinfer_old"


def rename_engines(rec):
    if isinstance(rec.get("engines"), list):
        rec["engines"] = [HEAD if e == SECOND else e for e in rec["engines"] if e != HEAD]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--headline", default="q4k")
    ap.add_argument("--second", default="int4")
    a = ap.parse_args()
    if a.dst.resolve() == a.src.resolve() or a.dst.exists():
        sys.exit(f"{a.dst} exists: give a new directory")
    decode = json.loads((a.src / "decode.json").read_text())
    prefill = json.loads((a.src / "prefill.json").read_text())
    want = {HEAD: a.headline, SECOND: a.second}
    bad, seen = [], 0

    def check(engine, rec, where):
        nonlocal seen
        if engine not in want or rec.get("error"):
            return
        seen += engine == SECOND
        if rec.get("quant") != want[engine]:
            bad.append(f"{where}: {engine} loaded {rec.get('quant')!r}, registered {want[engine]!r}")

    out = [copy.deepcopy(decode[0])]
    rename_engines(out[0])
    for r in decode[1:]:
        check(r.get("engine"), r, f"decode {r.get('model')}:{r.get('depth')}")
        if r.get("engine") == HEAD:
            continue
        r = copy.deepcopy(r)
        if r.get("engine") == SECOND:
            r["engine"] = HEAD
        out.append(r)
    pre = copy.deepcopy(prefill)
    rename_engines(pre["header"])
    for c in pre["cells"]:
        for e in (HEAD, SECOND):
            if e in c:
                check(e, c[e], f"first token {c.get('model')}:{c.get('depth')}")
        c.pop(HEAD, None)
        if SECOND in c:
            c[HEAD] = c.pop(SECOND)
    if bad:
        sys.exit("\n".join(bad))
    if not seen:
        sys.exit(f"no {SECOND} arm in {a.src}")
    a.dst.mkdir(parents=True)
    (a.dst / "decode.json").write_text(json.dumps(out, indent=2) + "\n")
    (a.dst / "prefill.json").write_text(json.dumps(pre, indent=2) + "\n")
    print(f"{a.dst}: {seen} records of the {a.second} arm, as {HEAD}")


if __name__ == "__main__":
    main()
