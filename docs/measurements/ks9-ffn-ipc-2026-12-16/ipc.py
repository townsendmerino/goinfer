#!/usr/bin/env python3
"""ipc.py OUTDIR TAG: instructions ÷ cycles (user mode) inside TAG's prefill windows, from `perf record -e cycles:u,instructions:u -c P -k CLOCK_MONOTONIC`.
Groups samples by leaf symbol class: the W4A8 matmul kernels (aikit linalg, symbol containing w4a8/W4A8), Go runtime, other. Reports overall IPC per class, the
per-thread IPC of the W4A8 class (threads holding at least 1% of its cycles), and cycles ÷ wall in the windows (CPUs' worth of user cycles at 1 GHz per CPU)."""
import sys, json, subprocess, collections, re, bisect, statistics
O, T = sys.argv[1:3]; J = json.load(open(f"{O}/{T}.json")); W = [(a / 1e9, b / 1e9) for a, b in J["wins"]]; st = [a for a, _ in W]
def inw(t): i = bisect.bisect_right(st, t) - 1; return i >= 0 and t <= W[i][1]
def cls(sym):
    if re.search(r"w4a8|W4A8", sym) and "linalg" in sym: return "W4A8 kernels"
    if sym.startswith("runtime."): return "Go runtime"
    return "other"
P = subprocess.Popen(["perf", "script", "-i", f"{O}/{T}.perf.data", "-F", "tid,time,period,event,ip,sym", "--ns"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1 << 20)
rx = re.compile(r"^\s*(\d+)\s+(\d+\.\d+):\s+(\d+)\s+(cycles:u|instructions:u):\s*(?:[0-9a-f]+\s+)?(.*)$")
C = collections.defaultdict(lambda: [0, 0]); TH = collections.defaultdict(lambda: [0, 0]); SY = collections.defaultdict(lambda: [0, 0]); bad = 0; n = 0
for l in P.stdout:
    m = rx.match(l)
    if not m: bad += 1; continue
    tid, t, per, ev, sym = int(m[1]), float(m[2]), int(m[3]), m[4], m[5].strip()
    if not inw(t): continue
    n += 1; k = 0 if ev == "cycles:u" else 1; c = cls(sym)
    C[c][k] += per; SY[sym][k] += per
    if c == "W4A8 kernels": TH[tid][k] += per
wall = sum(b - a for a, b in W); tot = sum(v[0] for v in C.values())
out = dict(tag=T, width=J["width"], wall=wall, samples=n, unparsed=bad, classes={}, threads={}, symbols={})
print(f"== {T}: width {J['width']}, {len(W)} windows, wall {wall:.3f} s, {n} samples in windows ({bad} lines unparsed); user cycles ÷ wall = {tot / wall / 1e9:.2f} G/s")
for c, (cy, ins) in sorted(C.items(), key=lambda x: -x[1][0]):
    print(f"  {c:14s} cycles {cy / 1e9:8.2f} G ({100 * cy / max(tot, 1):5.1f}%)  instructions {ins / 1e9:8.2f} G  IPC {ins / max(cy, 1):.3f}")
    out["classes"][c] = dict(cycles=cy, instructions=ins, ipc=ins / max(cy, 1))
kc = C["W4A8 kernels"][0]; ths = {t: v for t, v in TH.items() if v[0] >= 0.01 * kc}
ipcs = sorted(v[1] / max(v[0], 1) for v in ths.values())
if ipcs:
    print(f"  W4A8 per thread ({len(ths)} threads with >=1% of its cycles): IPC min {ipcs[0]:.3f} median {statistics.median(ipcs):.3f} max {ipcs[-1]:.3f}")
out["threads"] = {str(t): dict(cycles=v[0], instructions=v[1], ipc=v[1] / max(v[0], 1)) for t, v in ths.items()}
for s, (cy, ins) in sorted(SY.items(), key=lambda x: -x[1][0])[:8]:
    print(f"    {100 * cy / max(tot, 1):5.1f}%  IPC {ins / max(cy, 1):.3f}  {s[:110]}")
    out["symbols"][s] = dict(cycles=cy, instructions=ins)
json.dump(out, open(f"{O}/{T}.ipc.json", "w"), indent=1)
