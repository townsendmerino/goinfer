#!/usr/bin/env python3
"""benchpairs.py LOG: matched pairs from bench.sh's log. In a round the arms run base new new base; the first base is
matched with the first new and the second new with the second base. A pair is one ratio (base / new); nothing is pooled."""
import sys, statistics as st
from collections import defaultdict
d = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # shape -> round -> arm -> readings
order = []
for l in open(sys.argv[1]):
    f = l.split()
    if len(f) == 5 and f[0] == 'READ':
        if f[3] not in order: order.append(f[3])
        d[f[3]][int(f[1])][f[2]].append(float(f[4]))
won = tot = 0
print("| shape | old (ns/score) | new (ns/score) | speed-up | each pair |")
print("|---|---:|---:|---:|---|")
for s in order:
    pairs, b, n = [], [], []
    for r in sorted(d[s]):
        bb, nn = d[s][r]['base'], d[s][r]['new']
        if len(bb) == 2 and len(nn) == 2:
            pairs += [bb[0] / nn[0], bb[1] / nn[1]]; b += bb; n += nn
    won += sum(p > 1 for p in pairs); tot += len(pairs)
    print(f"| {s} | {st.median(b):.2f} | {st.median(n):.2f} | {st.median(b)/st.median(n):.2f}× | {', '.join(f'{p:.3f}' for p in pairs)} |")
print(f"\n{won} of {tot} pairs faster.")
