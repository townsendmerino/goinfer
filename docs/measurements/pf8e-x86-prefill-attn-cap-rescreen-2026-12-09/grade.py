#!/usr/bin/env python3
"""grade.py LOG: the screen's table and its pick, by the rule in the README.

For each cell and arm: the median of the process's timed readings (seconds to the first token), its ratio to cap 16's,
the attention workers the rule gave, busy CPUs and peak resident memory. Then each cap's geometric mean over the six
cells, the spread of the arms that ran the same worker count as cap 16 (the single-process noise), and the pick: the
smallest cap whose geometric mean is within 2% of the best and which has no cell under 0.97."""
import math, re, sys, statistics as st
from collections import defaultdict

t, busy, peak, workers, voids = defaultdict(list), defaultdict(list), {}, {}, []
for line in open(sys.argv[1]):
    if line.startswith('VOIDCELL') or (' VOID' in line and line.startswith(('CELL', 'GATE'))):
        voids.append(line.strip()); continue
    m = re.match(r'\s+([cw]\d+)-(\S+?)-(\d+) (.*)', line)
    if not m: continue
    key, rest = (m.group(1), f"{m.group(2)}@{m.group(3)}"), m.group(4)
    if r := re.search(r'rep=\d+: ttft ([\d.]+) ms .*busy ([\d.]+) cpus', rest):
        t[key].append(float(r.group(1)) / 1000); busy[key].append(float(r.group(2)))
    elif r := re.search(r'attention workers=(\d+)', rest): workers[key] = int(r.group(1))
    elif r := re.search(r'Maximum resident set size \(kbytes\): (\d+)', rest): peak[key] = int(r.group(1)) / 1024
cells = ['0.5B@512', '1.5B@512', 'phi3-mini@512', '0.5B@3900', '1.5B@3900', 'phi3-mini@3900']
arms = sorted({k[0] for k in t}, key=lambda a: (a[0], int(a[1:])))
med = {k: st.median(v) for k, v in t.items()}
print("| cell | arm | workers | first token (s) | against cap 16 | busy CPUs | peak resident (MiB) |")
print("|---|---|---:|---:|---:|---:|---:|")
for c in cells:
    for a in arms:
        if (a, c) not in med: continue
        base = med.get(('c16', c))
        print(f"| {c} | {'cap ' if a[0] == 'c' else 'forced '}{a[1:]} | {workers.get((a, c), '?')} | {med[(a, c)]:.3f} | "
              f"{base / med[(a, c)]:.3f} | {st.mean(busy[(a, c)]):.1f} | {peak.get((a, c), 0):,.0f} |")
caps = [a for a in arms if a[0] == 'c']
print()
G = {}
for a in caps:
    r = [med[('c16', c)] / med[(a, c)] for c in cells if (a, c) in med and ('c16', c) in med]
    if len(r) == len(cells):
        G[a] = math.exp(sum(map(math.log, r)) / len(r))
        print(f"cap {a[1:]}: geometric mean {G[a]:.3f} over {len(r)} cells, lowest cell {min(r):.3f}")
    else:
        print(f"cap {a[1:]}: {len(r)} of {len(cells)} cells, not graded")
same = [med[('c16', c)] / med[(a, c)] for c in cells for a in caps if a != 'c16' and (a, c) in med and workers.get((a, c)) == workers.get(('c16', c)) is not None]
if same: print(f"noise: {len(same)} arms ran cap 16's worker count; their ratios to it span {min(same):.3f} to {max(same):.3f}")
if G:
    best = max(G.values())
    ok = [a for a in G if G[a] >= best / 1.02 and min(med[('c16', c)] / med[(a, c)] for c in cells) >= 0.97]
    pick = min(ok, key=lambda a: int(a[1:])) if ok else None
    print(f"PICK {'cap ' + pick[1:] if pick else 'none'} (best geometric mean {best:.3f})")
for v in voids: print("void:", v)
