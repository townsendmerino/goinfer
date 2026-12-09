#!/usr/bin/env python3
"""ops.py OPS BASE NEW: where a prefill's time goes, arm BASE against arm NEW (A, K or F), from the per-operation
lines each process prints for its last timed reading: the counted ms per token of attention, of the feed-forward
blocks and of everything else, as the mean of the arm's two processes, and attention's share. OPS is those lines
of every process of a window, each behind its process's tag (`grep 'prefill op=' *.out` in the window's cell
directory). Printed as a Markdown table."""
import re, sys
from collections import defaultdict

d, base, new = sys.argv[1], sys.argv[2], sys.argv[3]
ops = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # cell -> arm -> op -> ms/tok of each process
for line in open(d):
    if m := re.match(r'([AKF])[12]-(\S+?)\.out:.*prefill op=(\S+)\s+calls\s+\d+\s+([\d.]+) ms/tok', line):
        ops[m.group(2)][m.group(1)][m.group(3)].append(float(m.group(4)))
mean = lambda v: sum(v) / len(v)
print("| model | prompt | attention (ms/token) | feed-forward (ms/token) | the rest (ms/token) | attention's share |")
print("|---|---:|---|---|---|---|")
for cell in ['0.5B-3900', '1.5B-3900', '0.5B-512', '1.5B-512', 'phi3-mini-512']:
    c = ops.get(cell)
    if not c or base not in c or new not in c: continue
    row = []
    for arm in (base, new):
        o = {k: mean(v) for k, v in c[arm].items()}
        att, ffn = o.get('attention', 0.0), o.get('ffn', 0.0)
        tot = sum(o.values())
        row.append((att, ffn, tot - att - ffn, att / tot if tot else 0.0))
    model, depth = cell.rsplit('-', 1)
    (a0, f0, r0, s0), (a1, f1, r1, s1) = row
    print(f"| {model} | {int(depth):,} | {a0:.3f} → {a1:.3f} | {f0:.3f} → {f1:.3f} | {r0:.3f} → {r1:.3f} | {s0:.0%} → {s1:.0%} |")
