#!/usr/bin/env python3
"""parts.py LOG: which part does what, from the three arms of a window log. For each cell the ratio of the medians of
A against K (aikit's kernels alone), K against F (goinfer's change on top of them) and A against F (both), with the
count of matched pairs faster under each. It runs pairs.py for the three comparisons and takes its speed-up column, so
the figures are the ones its tables print; the table is Markdown."""
import os, re, subprocess, sys

here = os.path.dirname(os.path.abspath(__file__))
cols, counts, order = {}, {}, []
for base, new in (('A', 'K'), ('K', 'F'), ('A', 'F')):
    out = subprocess.run([sys.executable, os.path.join(here, 'pairs.py'), sys.argv[1], base, new, 'md'], capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        f = [c.strip() for c in line.split('|')]
        if len(f) > 6 and f[5].endswith('×'):
            cell = (f[1], f[2])
            if cell not in order: order.append(cell)
            cols.setdefault(cell, {})[base + new] = f[5]
        elif m := re.match(r'(\d+) of (\d+) pairs faster', line):
            counts[base + new] = f"{m.group(1)} of {m.group(2)}"
print("| model | prompt | aikit's kernels alone | goinfer's change on top | both |")
print("|---|---:|---:|---:|---:|")
for cell in order:
    c = cols[cell]
    print(f"| {cell[0]} | {cell[1]} | {c['AK']} | {c['KF']} | {c['AF']} |")
print(f"| pairs faster | | {counts['AK']} | {counts['KF']} | {counts['AF']} |")
