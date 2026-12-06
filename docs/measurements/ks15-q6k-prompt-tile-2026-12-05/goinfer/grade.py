#!/usr/bin/env python3
"""grade.py DIR: KS15 amendment 2's reading (Q6_K), written before the run. Pairs are B against its neighbouring A in A B B A order;
speed-up = A's first token / B's. At 512: SHIP when the median is at least 1.02, 8 or more of 10 pairs are faster and B's peak is not more
than 16 MiB above A's; NO when the median is under 1.00 or 5 or fewer are faster; otherwise AMBIGUOUS (parked, to Francis)."""
import json, sys, collections, statistics as st
R = [json.loads(l) for l in open(sys.argv[1] + "/cells.jsonl")]; print("cells", len(R), "void", [r["tag"] for r in R if r["void"]] or "none")
G = collections.defaultdict(list)
for r in R:
    if not r["void"]: G[(r["model"], r["depth"])].append(r)
for k, g in G.items():
    g.sort(key=lambda r: int(r["tag"].split("-")[-2])); A = [r for r in g if r["bin"] == "A.test"]; B = [r for r in g if r["bin"] == "B.test"]
    m = lambda r: st.median(r["ttft"]); p = [m(a) / m(b) for a, b in zip(A, B)]; d = [a["dec"][0] / b["dec"][0] for a, b in zip(A, B) if b["dec"][0]]
    ra, rb = st.median(a["rss"] for a in A), st.median(b["rss"] for b in B); x, f = st.median(p), sum(v > 1 for v in p)
    line = f"{k}: first token A {st.median(map(m, A)):.0f} ms, B {st.median(map(m, B)):.0f} ms; pairs {[round(v, 3) for v in p]}; median {x:.3f}, {f} of {len(p)} faster"
    line += (f" | decode pairs median {st.median(d):.3f}" if d else "") + f" | peak MiB A {ra:.0f} B {rb:.0f}"
    if k == ("phi3-mini", 512):
        v = "SHIP" if x >= 1.02 and f >= 8 and rb <= ra + 16 else "NO" if x < 1.00 or f <= 5 else "AMBIGUOUS (parked, to Francis)"
        line += f"\n  VERDICT: {v} (band 1.03 to 1.10)"
    elif k == ("phi3-mini", 3900):
        line += "\n  reported, not graded (band 1.02 to 1.08)"
    print(line)
