#!/usr/bin/env python3
"""Never-swap for the E2B cells alone, from read-2026-12-01/procmem.jsonl (bar: each pair's VmHWM within 64 MB, no VmSwap growth).
Pairs the k-th new with the k-th old server of the whole run, exactly as score_speed.py does, and splits the pairs into the 20 that are E2B's and
the rest (refused or stopped loads, and the 1.5B cells that ran without graphs). Written after score_speed.py's FAIL on the whole run was seen."""
import json, os, sys
FIRST, LAST = 486978, 502655  # the first and last E2B server
r = [json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "read-2026-12-01", "procmem.jsonl")) if l.strip()]
r.sort(key=lambda d: d["first"])
pids = [d["pid"] for d in r]
e2b = set(pids[pids.index(FIRST):pids.index(LAST) + 1])
new = [d for d in r if d["name"] == "serve-cuda-new"]
old = [d for d in r if d["name"] == "serve-cuda-old"]
pairs = list(zip(new, old))
mine = [(n, o) for n, o in pairs if n["pid"] in e2b and o["pid"] in e2b]
if len(new) != len(old) or len(e2b) != 40 or len(mine) != 20:
    sys.exit(f"unexpected data: {len(new)} new, {len(old)} old, {len(e2b)} E2B servers, {len(mine)} E2B pairs")
def mb(p): return (p[0]["hwm_kb"] - p[1]["hwm_kb"]) / 1024
d = [mb(p) for p in mine]
swap = max(x["swap_peak_kb"] for x in r)
print(f"E2B: {len(d)} pairs, new - old VmHWM {min(d):+.1f} to {max(d):+.1f} MB -> {'PASS' if max(map(abs, d)) <= 64 and swap == 0 else 'FAIL'}")
print(f"peak VmSwap over every server: {swap} kB")
print("pairs outside 64 MB, none of them E2B's:", ", ".join(f"{n['pid']}/{o['pid']} {mb((n, o)):+.1f}" for n, o in pairs if abs(mb((n, o))) > 64 and (n, o) not in mine))
