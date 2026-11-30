#!/usr/bin/env python3
"""MOD8c speed read grade: per block, head (goinfer) / base (goinfer_old) cell rate; median of the ratios vs 0.99."""
import json, statistics, sys
rs = json.load(open(sys.argv[1]))
cells = [r for r in rs if isinstance(r, dict) and r.get("phase") == "A" and r.get("runs")]
by = {}
for r in cells:
    by.setdefault(r["block"], {})[r["engine"]] = r
print("| pair (block) | order | base tok/s | head tok/s | head/base | load1 at start (base, head) | available GB (base, head) | void starts |")
print("|---|---|---|---|---|---|---|---|")
ratios = []
for b in sorted(by):
    d = by[b]
    if "goinfer" not in d or "goinfer_old" not in d:
        print(f"| {b} | incomplete |"); continue
    h, o = d["goinfer"], d["goinfer_old"]
    hr, orr = statistics.mean(h["runs"]), statistics.mean(o["runs"])
    ratio = hr / orr
    ratios.append(ratio)
    order = "head first" if cells.index(h) < cells.index(o) else "base first"
    def st(r):
        m = r.get("machine", {}).get("start", r.get("machine", {}))
        la = m.get("loadavg"); av = m.get("available_mb")
        la = la[0] if isinstance(la, list) else la
        return (round(la, 2) if la is not None else None), (round(av / 1024, 1) if av else None)
    vs = len(h.get("void_starts", [])) + len(o.get("void_starts", []))
    print(f"| {b+1} | {order} | {orr:.2f} | {hr:.2f} | {ratio:.4f} | {st(o)[0]}, {st(h)[0]} | {st(o)[1]}, {st(h)[1]} | {vs} |")
if ratios:
    med = statistics.median(ratios)
    print(f"\npairs {len(ratios)}; median head/base {med:.4f}; min {min(ratios):.4f}; max {max(ratios):.4f}; "
          f"pairs >= 1: {sum(r >= 1 for r in ratios)}/{len(ratios)}")
    print("VERDICT:", "SHIPS (median >= 0.99)" if med >= 0.99 else "BELOW BAR (median < 0.99): revert the seams on the path")
