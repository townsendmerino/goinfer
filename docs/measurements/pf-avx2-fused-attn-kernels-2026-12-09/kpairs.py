#!/usr/bin/env python3
"""kpairs.py LOG [md]: the matched pairs of the kernel part of a window log.

A round runs old new new old; its first old is matched with its first new and its second new with its second old, and
each pair is one ratio (old ns/score over new). Nothing is pooled. A round that ran again after a void (a KRERUN line)
keeps only its second run."""
import re, sys, statistics as st
from collections import defaultdict

md = len(sys.argv) > 2 and sys.argv[2] == 'md'
rounds, order, voids, allocs = defaultdict(lambda: defaultdict(dict)), [], [], defaultdict(set)
for line in open(sys.argv[1]):
    if m := re.match(r'KRERUN (\d+)', line):
        rounds.pop(int(m.group(1)), None); continue
    if line.startswith('VOIDROUND') or ' VOID' in line and re.match(r'(CELL|GATE) r\d', line):
        voids.append(line.strip()); continue
    m = re.match(r'\s+READ r(\d+)-(base|new)([12]) (\S+) ([\d.]+) ns/score ([\d.]+) ns/op (\d+) allocs/op', line)
    if not m: continue
    r, arm, k, shape = int(m.group(1)), m.group(2), m.group(3), m.group(4)
    if shape not in order: order.append(shape)
    rounds[r][shape][arm + k] = (float(m.group(5)), float(m.group(6)))
    allocs[arm].add(int(m.group(7)))
won = tot = 0
rows = []
for shape in order:
    pairs, old, new = [], [], []
    for r in sorted(rounds):
        c = rounds[r].get(shape, {})
        if len(c) != 4: continue
        pairs += [c['base1'][0] / c['new1'][0], c['base2'][0] / c['new2'][0]]
        old += [c['base1'], c['base2']]; new += [c['new1'], c['new2']]
    if not pairs: continue
    won += sum(p > 1 for p in pairs); tot += len(pairs)
    rows.append((shape, old, new, pairs))
med = lambda v, i: st.median(x[i] for x in v)
if md:
    print("| shape | old (ms a tile) | new (ms a tile) | old (ns a score) | new (ns a score) | speed-up | pairs faster | each pair |")
    print("|---|---:|---:|---:|---:|---:|---:|---|")
for shape, old, new, pairs in rows:
    w = sum(p > 1 for p in pairs)
    if md:
        print(f"| {shape} | {med(old, 1)/1e6:.2f} | {med(new, 1)/1e6:.2f} | {med(old, 0):.2f} | {med(new, 0):.2f} | {med(old, 0)/med(new, 0):.2f}× | {w} of {len(pairs)} | {', '.join(f'{p:.3f}' for p in pairs)} |")
    else:
        print(f"{shape:20s} old {med(old, 0):6.2f} new {med(new, 0):6.2f} ns/score  x{med(old, 0)/med(new, 0):.3f}  {w}/{len(pairs)}  pairs {', '.join(f'{p:.3f}' for p in pairs)}")
print(("\n" if md else "# ") + f"{won} of {tot} pairs faster. allocs/op: old {sorted(allocs['base'])}, new {sorted(allocs['new'])}.")
for v in voids:
    print(("" if md else "# ") + "void: " + v)
