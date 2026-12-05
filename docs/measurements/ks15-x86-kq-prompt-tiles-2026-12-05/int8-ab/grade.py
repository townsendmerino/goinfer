#!/usr/bin/env python3
"""grade.py DIR: v1.88.0 option 2's reading, written before the run. r = B's first token / A's (above 1 = v1.88.0 slower), B against its neighbouring A.
At 512: SHOWS when the median r is at least 1.02 and 8 or more of 10 pairs are slower; DOES NOT SHOW when the median r is at most 1.01;
otherwise AMBIGUOUS. 128 is reported, not graded."""
import json, sys, collections, statistics as st
R = [json.loads(l) for l in open(sys.argv[1] + "/cells.jsonl")]; print("cells", len(R), "void", [r["tag"] for r in R if r["void"]] or "none")
G = collections.defaultdict(list)
for r in R:
    if not r["void"]: G[r["depth"]].append(r)
for k, g in sorted(G.items(), reverse=True):
    g.sort(key=lambda r: int(r["tag"].split("-")[-2])); A = [r for r in g if r["bin"] == "A.test"]; B = [r for r in g if r["bin"] == "B.test"]
    m = lambda r: st.median(r["ttft"]); p = [m(b) / m(a) for a, b in zip(A, B)]; x, s = st.median(p), sum(v > 1 for v in p)
    line = f"1.5B int8 at {k}: first token A {st.median(map(m, A)):.0f} ms, B {st.median(map(m, B)):.0f} ms; r (B/A) {[round(v, 3) for v in p]}; median {x:.3f}, {s} of {len(p)} slower | peak MiB A {st.median(a['rss'] for a in A):.0f} B {st.median(b['rss'] for b in B):.0f}"
    if k == 512:
        line += "\n  VERDICT: " + ("SHOWS (the regression is in a model)" if x >= 1.02 and s >= 8 else "DOES NOT SHOW" if x <= 1.01 else "AMBIGUOUS")
    else:
        line += "\n  reported, not graded"
    print(line)
