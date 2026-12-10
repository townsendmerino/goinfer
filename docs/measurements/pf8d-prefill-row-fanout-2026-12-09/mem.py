#!/usr/bin/env python3
"""mem.py LOG [md]: the memory runs of a window log (one-prompt processes at 3,900 tokens): each arm's peaks in MiB,
its median, and the median's ratio to arm A's, a group a line."""
import re, sys, statistics as st
from collections import defaultdict

md = len(sys.argv) > 2 and sys.argv[2] == 'md'
peak = defaultdict(lambda: defaultdict(list))
for line in open(sys.argv[1]):
    if m := re.match(r'\s+m([AFG])\d-(\S+?)-(\d+)\s+(\d+)\s+peak memory footprint', line):  # the laptop, through cell.sh
        peak[f"{m.group(2)}@{m.group(3)}"][m.group(1)].append(int(m.group(4)) / (1 << 20))
    elif m := re.match(r'MEM (\S+) (\w+) ([AFG]) \d: peak RSS ([\d.]+) MiB', line):  # Linux, through rsswatch.py
        peak[f"{m.group(1)} {'huge pages on' if m.group(2) == 'thp' else 'huge pages off'}"][m.group(3)].append(float(m.group(4)))
if md:
    print("| group | arm | peaks, MiB | median | against A |"); print("|---|---|---|---|---|")
for g, arms in peak.items():
    a = st.median(arms['A']) if arms['A'] else None
    for arm in sorted(arms):
        v = arms[arm]; med = st.median(v); r = f"{med / a:.4f}" if a and arm != 'A' else ""
        if md: print(f"| {g} | {arm} | {', '.join(f'{x:.1f}' for x in v)} | {med:.1f} | {r} |")
        else: print(f"{g:28s} {arm} peaks {' '.join(f'{x:8.1f}' for x in v)}  median {med:8.1f}  {('against A ' + r) if r else ''}")
