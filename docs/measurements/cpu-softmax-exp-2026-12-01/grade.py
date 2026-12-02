#!/usr/bin/env python3
"""Grades a cells.tsv of run_ab.py (README beside this file): per model and depth, the 10 A B B A pairs' B ÷ A tok/s, their median,
how many are faster, and each arm's median peak RSS. usage: grade.py cells.tsv"""
import sys, statistics as st

rows = [l.rstrip("\n").split("\t") for l in open(sys.argv[1]).read().splitlines()[1:]]
cells, rss = {}, {}
for r in rows:
    try:
        v = float(r[12])
    except ValueError:
        continue  # FAILED or VOID
    cells.setdefault((r[1], r[2]), {})[(int(r[3]), int(r[4]))] = v
    if r[11]:
        rss.setdefault((r[1], r[2], r[5]), []).append(int(r[11]))
for (m, d), c in cells.items():
    pr, A, B = [], [], []
    for b in range(1, 6):
        if all((b, k) in c for k in (1, 2, 3, 4)):
            pr += [c[(b, 2)] / c[(b, 1)], c[(b, 3)] / c[(b, 4)]]
            A += [c[(b, 1)], c[(b, 4)]]
            B += [c[(b, 2)], c[(b, 3)]]
    if pr:
        ra, rb = rss.get((m, d, "A"), [0]), rss.get((m, d, "B"), [0])
        print(f"{m} d{d}: pairs {len(pr)} median {st.median(pr):.4f} faster {sum(x > 1 for x in pr)}/{len(pr)} "
              f"range {min(pr):.3f}-{max(pr):.3f} A {st.mean(A):.3f} B {st.mean(B):.3f} tok/s; "
              f"peak RSS median A {st.median(ra)/1e6:.3f} GB B {st.median(rb)/1e6:.3f} GB")
