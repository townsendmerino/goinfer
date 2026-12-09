#!/usr/bin/env python3
"""mem.py LOG: the memory runs of a window log (one-prompt processes at 3,900 tokens, arm A against arm F): each
process's peak, the medians, and the ratio of the medians, a group a line."""
import re, sys, statistics as st
from collections import defaultdict

peak = defaultdict(lambda: defaultdict(list))
for line in open(sys.argv[1]):
    if m := re.match(r'\s+m([AF])\d-(\S+?)-(\d+)\s+(\d+)\s+peak memory footprint', line):  # the laptop, through cell.sh
        peak[f"{m.group(2)}@{m.group(3)}"][m.group(1)].append(int(m.group(4)) / (1 << 20))
    elif m := re.match(r'MEM (\S+) (\w+) ([AF]) \d: peak RSS ([\d.]+) MiB', line):  # Linux, through rsswatch.py
        peak[f"{m.group(1)} {'huge pages on' if m.group(2) == 'thp' else 'huge pages off'}"][m.group(3)].append(float(m.group(4)))
for group, v in peak.items():
    a, f = v['A'], v['F']
    if a and f:
        print(f"{group:28s} before {' / '.join(f'{x:,.1f}' for x in a)}  after {' / '.join(f'{x:,.1f}' for x in f)}  MiB;"
              f"  medians {st.median(a):,.1f} -> {st.median(f):,.1f} ({st.median(f)/st.median(a):.4f})")
