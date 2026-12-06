#!/usr/bin/env python3
"""KS15 kill-arm reading, written before the run: B/A pair ratios in A B B A order (A = row or tilenp)."""
import json, sys, statistics as st, collections
R = [json.loads(l) for l in open(sys.argv[1] + "/cells.jsonl")]; print("cells", len(R), "void", [r["tag"] for r in R if r["void"]] or "none")
G = collections.defaultdict(list)
for r in R:
    if not r["void"]: G["-".join(r["tag"].split("-")[:3])].append(r)
for k, g in G.items():
    g.sort(key=lambda r: int(r["tag"].split("-")[3])); A = [float(r["gmacs"]) for r in g if r["tag"].endswith(("-row", "-tilenp"))]; B = [float(r["gmacs"]) for r in g if r["tag"].endswith("-tile")]
    p = [b / a for a, b in zip(A, B)]; x = st.median(p)
    v = {"q4k-M512-W1": "KILLED" if x < 1.5 else "SURVIVES", "q4k-M512-W16": "PANELS KILLED" if x < 1.05 else "PANELS SURVIVE"}.get(k, "reported")
    print(f"{k}: A {st.median(A):.1f} GMAC/s, tile {st.median(B):.1f}; pairs {[round(y, 3) for y in p]}; median {x:.3f} -> {v}")
