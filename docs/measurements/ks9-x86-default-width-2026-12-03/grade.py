#!/usr/bin/env python3
"""Grades a run-*.sh log: grade.py LOG PAIRS, PAIRS like ON,NW,NG. A pair is the two arms in the same half of a block; a cell's value is the median of its
generations. The ratio is base / candidate (above 1: the second arm is faster)."""
import collections
import re
import statistics as st
import sys

cells, cur = {}, None
for l in open(sys.argv[1]):
    m = re.match(r"CELL (short|deep)-(\S+?)-b(\d)p(\d)-(\w) (.*)", l)
    if m:
        kind, model, b, p, arm, rest = m.groups()
        cur = dict(kind=kind, model=model, block=int(b), pos=int(p), arm=arm, void="VOID" in rest, tt=collections.defaultdict(list), dec=collections.defaultdict(list), ghz=None, hwm=None)
        cells[(kind, model, b, p, arm)] = cur
        continue
    if cur is None:
        continue
    if m := re.search(r"busy GHz median ([\d.]+)", l):
        cur["ghz"] = float(m[1])
    if m := re.search(r"depth=(\d+) rep=\d+: ttft ([\d.]+) ms, decode wall ([\d.]+)", l):
        cur["tt"][int(m[1])].append(float(m[2]))
        cur["dec"][int(m[1])].append(float(m[3]))
    if m := re.search(r"VmHWM_MiB=([\d.]+) VmSwap_kB=(\d+)", l):
        cur["hwm"], cur["swap"] = float(m[1]), int(m[2])
void = [k for k, c in cells.items() if c["void"] or c["hwm"] is None]
print("cells", len(cells), "void or incomplete", len(void), "peak VmSwap kB", max(c["swap"] for c in cells.values() if c["hwm"]))


def arm(kind, model, a):
    cs = [c for c in cells.values() if c["kind"] == kind and c["model"] == model]
    n = max((c["pos"] for c in cs), default=0)
    return {(c["block"], c["pos"] > n / 2): c for c in cs if c["arm"] == a and not c["void"] and c["hwm"]}


for a, b in sys.argv[2].split(","):
    print(f"\n== {a} -> {b}")
    for what, name in (("tt", "first token"), ("dec", "decode")):
        for model in ("0.5B", "1.5B", "phi3"):
            for kind, depths in (("short", (128, 512)), ("deep", (3900,))):
                A, B = arm(kind, model, a), arm(kind, model, b)
                ks = sorted(set(A) & set(B))
                for d in depths:
                    if not ks:
                        continue
                    va, vb = ([st.median(x[k][what][d]) for k in ks] for x in (A, B))
                    r = [x / y for x, y in zip(va, vb)]
                    ga, gb = (st.median(x[k]["ghz"] for k in ks) for x in (A, B))
                    print(f"{name:11s} {model:5s} @{d:<5d} {a}/{b} median {st.median(r):.3f}x ({min(r):.3f}-{max(r):.3f}), {b} faster {sum(x > 1 for x in r)}/{len(r)} | {st.median(va):.1f} -> {st.median(vb):.1f} ms | busy GHz {ga:.2f} -> {gb:.2f}")
print("\n== peak VmHWM, MiB, median an arm")
for model in ("0.5B", "1.5B", "phi3"):
    for kind in ("short", "deep"):
        o = [f"{a} {st.median(c['hwm'] for c in x.values()):.1f}" for a in "ONWGP" if (x := arm(kind, model, a))]
        if o:
            print(model, kind, " | ".join(o))
