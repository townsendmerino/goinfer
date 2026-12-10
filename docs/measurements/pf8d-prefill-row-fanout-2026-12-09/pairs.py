#!/usr/bin/env python3
"""pairs.py LOG BASE NEW [md]: the matched pairs of a window log, arm BASE against arm NEW (A, F or G).

A process's reading is the median of its timed first-token times. BASE's i-th process is matched with NEW's i-th
process, and each pair is one ratio (BASE reading / NEW reading); nothing is pooled across processes. A cell that ran
again after a void (a RERUN line) keeps only its second run. With `md` the rows print as a Markdown table."""
import re, sys, statistics as st
from collections import defaultdict

log, base, new = sys.argv[1], sys.argv[2], sys.argv[3]
md = len(sys.argv) > 4 and sys.argv[4] == 'md'
new_cell = lambda: {'t': defaultdict(list), 'busy': defaultdict(list), 'alloc': defaultdict(list), 'mallocs': defaultdict(list)}
cells, order, voids = defaultdict(new_cell), [], []
for line in open(log):
    if m := re.match(r'RERUN (\S+)@(\d+)', line):
        cells[f"{m.group(1)}@{m.group(2)}"] = new_cell(); continue
    if line.startswith('VOIDCELL') or ' VOID' in line and line.startswith(('CELL', 'GATE')):
        voids.append(line.strip()); continue
    m = re.match(r'\s+([AFG]\d)-(\S+?)-(\d+) (.*)', line)
    if not m: continue
    tag, cell, rest = m.group(1), f"{m.group(2)}@{m.group(3)}", m.group(4)
    if cell not in order: order.append(cell)
    c = cells[cell]
    if r := re.search(r'rep=\d+: ttft ([\d.]+) ms .*busy ([\d.]+) cpus', rest):
        c['t'][tag].append(float(r.group(1))); c['busy'][tag[0]].append(float(r.group(2)))
    elif r := re.search(r'rep=\d+ mem: mallocs (\d+)\s+allocated ([\d.]+) MB', rest):
        c['mallocs'][tag[0]].append(int(r.group(1))); c['alloc'][tag[0]].append(float(r.group(2)))

won = tot = 0
rows = []
for cell in order:
    t = cells[cell]['t']
    ids = sorted({k[1:] for k in t if k[0] == base} & {k[1:] for k in t if k[0] == new}, key=int)
    if not ids: continue
    a = [st.median(t[base + i]) for i in ids]; n = [st.median(t[new + i]) for i in ids]
    r = [p / q for p, q in zip(a, n)]
    won += sum(v > 1 for v in r); tot += len(r)
    c = cells[cell]
    rows.append((cell, st.median(a), st.median(n), st.median(r), min(r), max(r), sum(v > 1 for v in r), len(r), r,
                 st.mean(c['busy'][base]), st.mean(c['busy'][new]),
                 st.median(c['alloc'][base]) if c['alloc'][base] else 0, st.median(c['alloc'][new]) if c['alloc'][new] else 0))
if md:
    print(f"| cell | {base} ms | {new} ms | median ratio | pairs (ratio {base}/{new}) | faster | busy CPUs {base} → {new} | MiB allocated {base} → {new} |")
    print("|---|---|---|---|---|---|---|---|")
    for cell, a, n, mr, lo, hi, w, k, r, ba, bn, aa, an in rows:
        print(f"| {cell} | {a:.1f} | {n:.1f} | {mr:.3f}× | {', '.join(f'{v:.3f}' for v in r)} | {w} of {k} | {ba:.2f} → {bn:.2f} | {aa:.1f} → {an:.1f} |")
else:
    for cell, a, n, mr, lo, hi, w, k, r, ba, bn, aa, an in rows:
        print(f"{cell:16s} {base} {a:9.1f} ms  {new} {n:9.1f} ms  median ratio {mr:.3f}  pairs {' '.join(f'{v:.3f}' for v in r)}  faster {w}/{k}  busy {ba:.2f} -> {bn:.2f}  alloc MiB {aa:.1f} -> {an:.1f}")
print(f"{'**' if md else ''}{won} of {tot} pairs faster ({new} against {base}).{'**' if md else ''}")
for v in voids: print("void:", v)
