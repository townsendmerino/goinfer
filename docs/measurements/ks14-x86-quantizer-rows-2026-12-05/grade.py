#!/usr/bin/env python3
"""grade.py DIR: KS14's reading, written before the run. Pairs are B against its neighbouring A in A B B A order; speed-up = A's first token / B's."""
import json, sys, collections, statistics as st
R = [json.loads(l) for l in open(sys.argv[1] + "/cells.jsonl")]; print("cells", len(R), "void", [r["tag"] for r in R if r["void"]] or "none")
G = collections.defaultdict(list)
for r in R:
    if not r["void"]: G[(r["model"], r["depth"])].append(r)
for k, g in G.items():
    g.sort(key=lambda r: int(r["tag"].split("-")[-2])); A = [r for r in g if r["bin"] == "A.test"]; B = [r for r in g if r["bin"] == "B.test"]
    m = lambda r: st.median(r["ttft"]); p = [m(a) / m(b) for a, b in zip(A, B)]; d = [a["dec"][0] / b["dec"][0] for a, b in zip(A, B) if b["dec"][0]]
    line = f"{k}: first token A {st.median(map(m, A)):.0f} ms, B {st.median(map(m, B)):.0f} ms; pairs {[round(x, 3) for x in p]}; median {st.median(p):.3f}, {sum(x > 1 for x in p)} of {len(p)} faster"
    line += (f" | decode pairs median {st.median(d):.3f}" if d else "") + f" | peak MiB A {st.median(a['rss'] for a in A):.0f} B {st.median(b['rss'] for b in B):.0f}"
    if k == ("phi3-mini", 512):
        x = st.median(p); line += "\n  VERDICT: " + ("SHIP" if sum(v > 1 for v in p) >= 9 and x >= 1.05 else "KILL" if x < 1.02 else "PARKED, to Francis")
    print(line)
