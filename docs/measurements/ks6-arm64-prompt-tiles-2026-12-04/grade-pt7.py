#!/usr/bin/env python3
"""Grades run-pt7-window.sh's counters.tsv by the rule registered in this folder's README (2026-12-12). Void cells are listed, never averaged.
The last line, `PT7 GRADE ...`, carries the whole grade. With --window2 (run-pt7-window2.sh's table) each cell line adds the test process's
own compressed figures, and a window with no valid cell takes the added outcome of the README's "Amendment, 2026-12-13"."""
import csv, statistics as st, sys

rows = list(csv.DictReader(open(sys.argv[1]), delimiter="\t"))
window2 = "--window2" in sys.argv[2:]
valid = {a: [r for r in rows if r["arm"] == a and r["verdict"] == "valid"] for a in "ABT"}
void = [r for r in rows if r["verdict"] != "valid"]
f = lambda r: float(r["fwd_ms"])

def arm(a):
    v = [f(r) for r in valid[a]]
    return f"{a} n={len(v)}" + (f" median {st.median(v):.2f} ({min(v):.2f}-{max(v):.2f}) ms/tok" if v else "")

pairs = []
for b in sorted({int(r["block"]) for r in rows}):
    c = {r["arm"]: r for r in rows if int(r["block"]) == b and r["arm"] in "AB"}
    if len(c) == 2 and all(r["verdict"] == "valid" for r in c.values()):
        pairs.append((b, f(c["A"]), f(c["B"])))
for r in rows:
    print(f"cell {r['cell']:>2} block {r['block']:>2} {r['arm']} {r['start']} {r['verdict']:14} fwd {r['fwd_ms']:>7} ms/tok  ttft {r['ttft_ms']:>9} ms  "
          f"page-outs +{r['d_pageouts']} swap-outs +{r['d_swapouts']} reclaimable {r['reclaimable_mib']} MiB load {r['loadavg1']}"
          + (f"  process compressed max {r['max_compressed_bytes']} peak {r['max_compressed_peak_bytes']} B over {r['samples']} samples" if window2 else ""))
for b, x, y in pairs:
    print(f"pair block {b}: A {x:.2f} B {y:.2f}  B-A {y - x:+.2f} ms/tok  B/A {y / x:.3f}")

if window2 and not any(valid.values()):
    verdict = ("WINDOW NOT VALID: no valid cell; nothing concluded; by the amendment of 2026-12-13 the decode-after-long-prompt gap is "
               "closed as not measurable on this machine by day or night")
elif not pairs and not valid["T"]:
    verdict = "WINDOW NOT VALID: no valid pair and no valid T cell; nothing concluded"
elif len(pairs) < 6:
    verdict = f"NOT ANSWERED for A against B: {len(pairs)} valid pairs of the 6 registered; the valid values are quoted"
else:
    r = [y / x for _, x, y in pairs]; med = st.median(r); slower = sum(x > 1 for x in r)
    if med >= 1.10 and slower >= 5: verdict = f"GAP REPRODUCES: B slower in {slower} of {len(r)} pairs, median B/A {med:.3f}"
    elif 0.95 <= med <= 1.05: verdict = f"NO DIFFERENCE SHOWN: median B/A {med:.3f}, B slower in {slower} of {len(r)} pairs"
    else: verdict = f"PARKED: median B/A {med:.3f}, B slower in {slower} of {len(r)} pairs"
t = [f(r) for r in valid["T"]][:6]
trule = ("T (the 225 ms rule of 2026-12-11): " + ("fewer than six valid cells, not answered" if len(t) < 6 else
         "did not recur" if max(t) < 225 else f"{sum(x >= 225 for x in t)} of six at or above 225 ms, the gap stays"))
diffs = " ".join(f"{y - x:+.2f}" for _, x, y in pairs) or "none"
voids = " ".join(f"{r['cell']}{r['arm']}({r['verdict']},{r['fwd_ms']})" for r in void) or "none"
print(f"PT7 GRADE {verdict} | valid cells: {arm('A')}; {arm('B')}; {arm('T')} | matched B-A ms/tok over {len(pairs)} valid pairs: {diffs}"
      + (f", median {st.median([y - x for _, x, y in pairs]):+.2f}" if pairs else "") + f" | {trule} | cells not valid, listed and not averaged ({len(void)} of {len(rows)}): {voids}")
