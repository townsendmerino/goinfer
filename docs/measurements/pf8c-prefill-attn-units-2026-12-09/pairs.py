#!/usr/bin/env python3
"""pairs.py LOG BASE NEW [md]: the matched pairs of a window log, arm BASE against arm NEW (A, K or F).

Reading j of BASE's i-th process is matched with reading j of NEW's i-th process, and each pair is one ratio
(BASE time / NEW time); nothing is pooled. A cell that ran again after a void (a RERUN line) keeps only its second
run. With `md` the rows print as Markdown tables: the times, then the memory of the same processes."""
import re, sys, statistics as st
from collections import defaultdict

log, base, new = sys.argv[1], sys.argv[2], sys.argv[3]
md = len(sys.argv) > 4 and sys.argv[4] == 'md'
new_cell = lambda: {'t': defaultdict(list), 'busy': defaultdict(list), 'peak': defaultdict(list), 'alloc': defaultdict(list), 'mallocs': defaultdict(list)}
cells, order, voids = defaultdict(new_cell), [], []
for line in open(log):
    m = re.match(r'RERUN (\S+)@(\d+)', line)
    if m:
        cells[f"{m.group(1)}@{m.group(2)}"] = new_cell(); continue
    if line.startswith('VOIDCELL') or ' VOID' in line and line.startswith(('CELL', 'GATE')):
        voids.append(line.strip()); continue
    m = re.match(r'\s+([AKF][12])-(\S+?)-(\d+) (.*)', line)
    if not m: continue
    tag, cell, rest = m.group(1), f"{m.group(2)}@{m.group(3)}", m.group(4)
    if cell not in order: order.append(cell)
    c = cells[cell]
    if r := re.search(r'rep=\d+: ttft ([\d.]+) ms .*busy ([\d.]+) cpus', rest):
        c['t'][tag].append(float(r.group(1))); c['busy'][tag[0]].append(float(r.group(2)))
    elif r := re.search(r'rep=\d+ mem: mallocs (\d+)\s+allocated ([\d.]+) MB', rest):
        c['mallocs'][tag[0]].append(int(r.group(1))); c['alloc'][tag[0]].append(float(r.group(2)))
    elif r := re.search(r'(\d+)\s+peak memory footprint', rest):
        c['peak'][tag[0]].append(int(r.group(1)) / (1 << 20))
    elif r := re.search(r'Maximum resident set size \(kbytes\): (\d+)', rest):
        c['peak'][tag[0]].append(int(r.group(1)) / 1024)

rows, won, tot = [], 0, 0
for cell in order:
    c = cells[cell]; t = c['t']
    a, n = t[base + '1'] + t[base + '2'], t[new + '1'] + t[new + '2']
    if not a or not n: continue
    r = [p / q for k in '12' for p, q in zip(t[base + k], t[new + k])]
    won += sum(v > 1 for v in r); tot += len(r)
    rows.append((cell, c, a, n, r))
span = lambda v, f: "n/a" if not v else f.format(min(v)) if min(v) == max(v) else f"{f.format(min(v))} to {f.format(max(v))}"
if md:
    print("| model | prompt | before | after | speed-up | each pair | busy CPUs |")
    print("|---|---:|---:|---:|---:|---|---|")
    for cell, c, a, n, r in rows:
        model, depth = cell.split('@')
        print(f"| {model} | {int(depth):,} | {st.median(a)/1000:.3f} s | {st.median(n)/1000:.3f} s | {st.median(a)/st.median(n):.2f}× | "
              f"{', '.join(f'{v:.3f}' for v in r)} | {st.mean(c['busy'][base]):.2f} → {st.mean(c['busy'][new]):.2f} |")
    print(f"\n{won} of {tot} pairs faster.\n")
    print("| model | prompt | peak memory of each process (MiB) | allocated per prefill (MB) | mallocs per prefill |")
    print("|---|---:|---|---|---|")
    for cell, c, a, n, r in rows:
        model, depth = cell.split('@')
        print(f"| {model} | {int(depth):,} | {' / '.join(f'{v:,.0f}' for v in c['peak'][base])} → {' / '.join(f'{v:,.0f}' for v in c['peak'][new])} | "
              f"{span(c['alloc'][base], '{:.1f}')} → {span(c['alloc'][new], '{:.1f}')} | {span(c['mallocs'][base], '{:,}')} → {span(c['mallocs'][new], '{:,}')} |")
else:
    for cell, c, a, n, r in rows:
        print(f"{cell:15s} {base} {st.median(a)/1000:7.3f} s  {new} {st.median(n)/1000:7.3f} s  x{st.median(a)/st.median(n):.3f}  pairs {', '.join(f'{v:.3f}' for v in r)}"
              f"  peak MiB {base} {'/'.join(f'{v:.0f}' for v in c['peak'][base])} {new} {'/'.join(f'{v:.0f}' for v in c['peak'][new])}"
              f"  alloc MB {base} {span(c['alloc'][base], '{:.1f}')} {new} {span(c['alloc'][new], '{:.1f}')}"
              f"  busy {base} {st.mean(c['busy'][base]):.2f} {new} {st.mean(c['busy'][new]):.2f}")
    print(f"# {won} of {tot} pairs faster")
for v in voids:
    print(("" if md else "# ") + "void: " + v)
