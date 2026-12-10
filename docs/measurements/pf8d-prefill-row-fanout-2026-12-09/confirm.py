#!/usr/bin/env python3
"""confirm.py LOG: the confirmation run of confirm.md read from its log: each process's three first-token times with
the CPU seconds of each pass, the six base-over-new pair ratios, the base arm's span, and the outcome by the rule."""
import re, sys, statistics as st

proc = {}
for line in open(sys.argv[1]):
    if line.startswith('RERUN'):
        proc = {}
    elif m := re.match(r'\s+([AF]\d)-1\.5B-3900 .*rep=\d+: ttft ([\d.]+) ms\s+cpu ([\d.]+) s', line):
        proc.setdefault(m.group(1), []).append((float(m.group(2)), float(m.group(3))))
print("| process | first-token ms | CPU s a pass | reading (median), ms |"); print("|---|---|---|---|")
for k, v in proc.items():
    print(f"| {k} | {', '.join(f'{t:.0f}' for t, _ in v)} | {', '.join(f'{c:.1f}' for _, c in v)} | {st.median(t for t, _ in v):.1f} |")
med = {k: st.median(t for t, _ in v) for k, v in proc.items() if len(v) == 3}
if any(f"{a}{i}" not in med for a in "AF" for i in range(1, 7)):
    sys.exit("OUTCOME: not complete: fewer than twelve valid processes")
ratios = [med[f"A{i}"] / med[f"F{i}"] for i in range(1, 7)]
base = [med[f"A{i}"] for i in range(1, 7)]
span = max(base) / min(base)
print(f"\npairs (base over new): {', '.join(f'{r:.3f}' for r in ratios)}; median {st.median(ratios):.3f}")
print(f"pairs under 0.95: {sum(r < 0.95 for r in ratios)}; under 0.97: {sum(r < 0.97 for r in ratios)}")
print(f"base span: {span:.3f} (largest over smallest of the six base readings, {min(base):.1f} to {max(base):.1f} ms)")
if span > 1.15:
    out = "not steady: the base span is over 1.15, the run decides nothing"
elif st.median(ratios) >= 0.98 and sum(r < 0.95 for r in ratios) <= 1:
    out = "not slower"
elif sum(r < 0.97 for r in ratios) >= 5:
    out = "slower"
else:
    out = "undecided"
print(f"OUTCOME: {out}")
