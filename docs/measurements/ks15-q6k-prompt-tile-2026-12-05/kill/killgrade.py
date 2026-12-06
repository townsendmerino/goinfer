#!/usr/bin/env python3
"""KS15 amendment 2, Q6_K kill-arm reading, written before the run: tile/row pair ratios in row tile tile row order. Exit 1 when killed."""
import json, sys, statistics as st, collections
R = [json.loads(l) for l in open(sys.argv[1] + "/cells.jsonl")]; print("cells", len(R), "void", [r["tag"] for r in R if r["void"]] or "none")
G = collections.defaultdict(list); killed = True
for r in R:
    if not r["void"]: G["-".join(r["tag"].split("-")[:3])].append(r)
for k, g in G.items():
    g.sort(key=lambda r: int(r["tag"].split("-")[3])); A = [float(r["gmacs"]) for r in g if r["tag"].endswith("-row")]; B = [float(r["gmacs"]) for r in g if r["tag"].endswith("-tile")]
    p = [b / a for a, b in zip(A, B)]; x = st.median(p); v = "reported"
    if k == "q6k-M512-W1":
        v = "KILLED (under 1.25)" if x < 1.25 else "SURVIVES" + (" (band 1.35 to 2.0)" if x >= 1.35 else " (below the band 1.35 to 2.0)"); killed = x < 1.25
    print(f"{k}: row {st.median(A):.1f} GMAC/s, tile {st.median(B):.1f}; pairs {[round(y, 3) for y in p]}; median {x:.3f} -> {v}")
sys.exit(1 if killed else 0)
