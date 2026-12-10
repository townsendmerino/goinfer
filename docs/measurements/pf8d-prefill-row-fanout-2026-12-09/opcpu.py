#!/usr/bin/env python3
"""opcpu.py OUT... : per operation of the batched prefill walk, from the instrumented binary's `opcpu` lines (wall time
and the process's CPU time inside each operation, mean of the process's timed passes): ms per token of wall and of CPU,
busy CPUs (CPU / wall), share of the pass's wall, and bound = wall - CPU / CORES (env CORES), what the operation would
give back if its CPU time were spread evenly over CORES: an upper limit."""
import os, re, sys, collections
C = int(os.environ.get("CORES", "8"))
OPS = {1: "norm", 2: "proj q/k/v", 3: "qk norm", 4: "rope", 5: "attn temp", 6: "attention", 7: "out gate", 8: "proj o", 9: "ffn", 10: "residual"}
for f in sys.argv[1:]:
    d = collections.defaultdict(lambda: [0.0, 0.0, 0]); reps = set(); depth = 0; tt = []
    for l in open(f):
        if m := re.search(r'depth=(\d+) rep=(\d+) opcpu (\S+)\s+calls\s+(\d+)\s+wall\s+([\d.]+) ms\s+cpu\s+([\d.]+) ms', l):
            depth = int(m.group(1)); reps.add(m.group(2)); o = d[m.group(3)]; o[0] += float(m.group(5)); o[1] += float(m.group(6)); o[2] += int(m.group(4))
        elif m := re.search(r'rep=\d+: ttft ([\d.]+) ms  cpu ([\d.]+) s', l): tt.append((float(m.group(1)), float(m.group(2))))
    n = max(1, len(reps)); name = lambda k: OPS.get(int(k[3:]), k) if k.startswith("op:") else "  " + k[4:]
    tw = sum(v[0] for k, v in d.items() if k.startswith("op:")) / n; tc = sum(v[1] for k, v in d.items() if k.startswith("op:")) / n
    print(f"== {os.path.basename(f)}: {n} passes, ttft {', '.join(f'{a:.0f}' for a, _ in tt)} ms; operations' wall {tw:.0f} ms, CPU {tc / 1000:.2f} s, busy {tc / tw:.2f}; process CPU {', '.join(f'{b:.2f}' for _, b in tt)} s")
    print(f"  {'operation':14s} {'calls':>5s} {'wall ms/tok':>11s} {'wall%':>6s} {'CPU ms/tok':>10s} {'CPU%':>5s} {'busy':>5s} {'bound%':>7s}")
    for k, v in sorted(d.items(), key=lambda x: (not x[0].startswith("op:"), -x[1][0])):
        w, c = v[0] / n, v[1] / n
        print(f"  {name(k):14s} {v[2] // n:5d} {w / depth:11.4f} {100 * w / tw:5.1f}% {c / depth:10.4f} {100 * c / tc:4.1f}% {c / w:5.2f} {100 * max(0, w - c / C) / tw:6.1f}%")
