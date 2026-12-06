#!/usr/bin/env python3
"""analyse.py OUTDIR TAG: reads `go tool trace -d=parsed` and says, inside the prefill windows, how many goroutines run at each moment and which operation they are in.
n(t) = goroutines Running (exact, from the trace's state transitions). An operation's CPU, wall and idle time come from the 100 Hz CPU samples: a sample taken while n run stands for 10 ms of CPU,
10/n ms of wall and 10 x max(0, 16 - n)/n ms of idle CPU below 16 (the 5900XT's cores, and the peers' thread count)."""
import sys, json, subprocess, collections, bisect
O, T = sys.argv[1:3]; W = json.load(open(f"{O}/{T}.json"))["wins"]; C = 16
RULES = [  # first match anywhere in the stack (leaf first); names fixed from the 128-token check, before any registered cell
    ("the trace itself", ("runtime.makeTraceFrames", "runtime.dumpStacksRec", "runtime.traceAdvance", "traceLocker", "runtime.(*traceMap)")),
    ("gc", ("runtime.gcBgMarkWorker", "runtime.gcAssist", "runtime.bgsweep", "runtime.gcDrain")),
    ("attn: softmax exp", ("attn.SoftmaxExp", "attn.softmaxExp", "math.archExp&attn.", "math.Exp&attn.")),
    ("attn: K.Q and V products", ("linalg.(*Workspace)&attn", "linalg.blocked&attn", "linalg.dotFMA&attn", "linalg.accumRow&attn", "attn.qkAcc64", "attn.avAcc64", "attn.MatmulQK", "attn.MatmulAV", "linalg.(*Workspace)")),
    ("attn: rest of the tile", ("attn.attendTile", "attn.AttendTile", "cpuengine.attendTileFused", "cpuengine.(*kvAttend)", "cpuengine.AttendBatched", "attn.")),
    ("activation", ("elem.SwiGLU", "elem.swiglu", "elem.GeGLU", "elem.geglu", "cpuengine.Swiglu", "cpuengine.activateRows", "elem.siluF64")),
    ("matmul: quantize the activations", ("linalg.quantizeRows", "linalg.quantizeRow", "linalg.QuantizeRow", "linalg.QuantizeActivations", "linalg.quantizeActGrouped", "linalg.q4kActSums")),
    ("matmul: int4 / int8 weights", ("linalg.w4a8", "linalg.matmulBTW4A8", "linalg.MatmulBTW4A8", "linalg.w8a8", "linalg.MatmulBTW8A8", "linalg.dotW4A8", "linalg.matmulBTW8A8", "linalg.dotI8", "linalg.matmulW8A8")),
    ("matmul: Q4_K / Q5_K / Q6_K weights", ("Q4K", "Q5K", "Q6K", "matmulKQuant", "q4kTile", "q5kTile", "q6kTile", "kqTiled", "kqInterleave")),
    ("rope", ("Rope", "rope", "RoPE")), ("norm", ("Norm", "norm")), ("residual", ("AddResidual", "Residual")),
    ("fan-out start and stop", ("runtime.schedule", "runtime.newproc", "runtime.mcall", "runtime.goready", "runtime.ready", "runtime.wakep", "parallelSpawnCols", "sync.(*WaitGroup)")),
]
def region(fr):
    for name, pats in RULES:
        for p in pats:
            if all(any(q in f for f in fr) for q in p.split("&")): return name
    return "other: " + (next((f for f in fr if not f.startswith("runtime.")), fr[0] if fr else "?"))
lo, hi = W[0][0], W[-1][1]; st = [a for a, _ in W]
def inw(t): i = bisect.bisect_right(st, t) - 1; return i >= 0 and t <= W[i][1]
P = subprocess.Popen(["go", "tool", "trace", "-d=parsed", f"{O}/{T}.trace"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1 << 20)
run = set(); last = None; H = collections.Counter(); samp = []; cur = None; spawns = 0
def seg(a, b, n):  # add [a, b) clipped to the windows
    for x, y in W:
        u, v = max(a, x), min(b, y)
        if v > u: H[n] += v - u
for l in P.stdout:
    if l[0] == "M":
        if cur is not None: samp.append(cur); cur = None
        if "StateTransition" in l and "GoID=" in l:
            t = int(l.split("Time=")[1].split(" ")[0]); g = l.split("GoID=")[1].split(" ")[0]; tr = l.split("GoID=")[1].split(" ")[1]; a, b = tr.split("->")
            if last is not None and t > last and t >= lo and last <= hi: seg(last, t, len(run))
            last = t
            if b == "Running": run.add(g)
            elif a == "Running": run.discard(g)
            if a == "NotExist" and inw(t): spawns += 1
        elif "StackSample" in l:
            t = int(l.split("Time=")[1].split()[0])
            if inw(t): cur = (max(1, len(run)), [])
    elif cur is not None and l[0] == "\t" and l[1] != "\t": cur[1].append(l.split(" @ ")[0].strip().replace("github.com/townsendmerino/", ""))
if cur: samp.append(cur)
wall = sum(b - a for a, b in W) / 1e9; cpu = sum(n * v for n, v in H.items()) / 1e9; unused = sum(max(0, C - n) * v for n, v in H.items()) / 1e9
print(f"== {T}: wall {wall:.3f} s over {len(W)} passes, running goroutines {cpu / wall:.2f} on average, CPU {cpu:.2f} s, idle below {C}: {unused:.2f} CPU-s = {100 * unused / (C * wall):.0f}% of {C} CPUs; {spawns} goroutines started, {len(samp)} samples")
bands = [(0, 0), (1, 1), (2, 5), (6, 7), (8, 12), (13, 16), (17, 31), (32, 99)]
print("  wall share by goroutines running: " + " | ".join(f"{a if a == b else f'{a}-{b}' if b < 99 else '32+'}: {100 * sum(v for n, v in H.items() if a <= n <= b) / 1e9 / wall:.1f}%" for a, b in bands))
R = collections.defaultdict(list)
for n, fr in samp: R[region(fr)].append(n)
k = cpu / (0.01 * len(samp))  # samples to the trace's own CPU time
ww = sum(1 / n for ns in R.values() for n in ns); z = H[0] / 1e9
print(f"  sample scale {k:.3f} (1 = the samples and the trace agree on CPU time); wall with nothing running {1000 * z:.1f} ms")
print(f"  {'operation':40s} {'wall s':>8s} {'wall%':>6s} {'CPU s':>8s} {'mean run':>8s} {'p50 n':>5s} {'idle<16 CPU-s':>13s} {'idle%':>6s} {'bound: wall - CPU/16':>20s}")
tot = sum(0.01 * k * max(0, C - n) / n for ns in R.values() for n in ns) or 1; out = {}
for r, ns in sorted(R.items(), key=lambda x: -sum(1 / n for n in x[1])):
    c = 0.01 * k * len(ns); w = sum(0.01 * k / n for n in ns); u = sum(0.01 * k * max(0, C - n) / n for n in ns); s = max(0, w - c / C); out[r] = dict(wall=w, cpu=c, idle=u, bound=s, p50=sorted(ns)[len(ns) // 2])
    if w / wall >= 0.005: print(f"  {r[:40]:40s} {w:8.3f} {100 * w / wall:5.1f}% {c:8.2f} {c / w:8.1f} {sorted(ns)[len(ns) // 2]:5d} {u:13.2f} {100 * u / tot:5.1f}% {s:12.3f} = {100 * s / wall:4.1f}%")
print(f"  sum of the operations' wall {sum(v['wall'] for v in out.values()):.3f} s ({100 * sum(v['wall'] for v in out.values()) / wall:.0f}% of the window)")
json.dump(dict(tag=T, wall=wall, cpu=cpu, unused=unused, hist={str(n): v / 1e9 for n, v in H.items()}, ops=out, scale=k, spawns=spawns), open(f"{O}/{T}.ops.json", "w"), indent=1)
