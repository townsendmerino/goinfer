#!/usr/bin/env python3
"""leaves.py OUTDIR TAG prefill|decode [GENS]: analyse.py's rules, printing each operation's leading leaf functions (share of the
operation's wall), to show which kernels each rule caught."""
import sys, collections, runpy
sys.argv = [sys.argv[0]] + sys.argv[1:]
g = runpy.run_path(sys.argv[0].replace("leaves.py", "analyse.py"), run_name="analyse")
L = collections.defaultdict(collections.Counter)
for n, fr in g["samp"]:
    leaf = next((f for f in fr if not f.startswith("runtime.")), fr[0] if fr else "?")
    L[g["region"](fr)][leaf.split("/")[-1]] += 1 / n
for r, c in sorted(L.items(), key=lambda x: -sum(x[1].values())):
    t = sum(c.values())
    if t / sum(sum(v.values()) for v in L.values()) >= 0.01: print(f"  {r}: " + ", ".join(f"{k} {100 * v / t:.0f}%" for k, v in c.most_common(4)))
