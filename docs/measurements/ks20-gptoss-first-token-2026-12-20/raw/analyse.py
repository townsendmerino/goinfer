#!/usr/bin/env python3
"""analyse.py OUTDIR TAG prefill|decode [GENS]: GENS (e.g. 0,1,2) keeps only those generations; the ks16 analyse.py, on this machine's 8 hardware threads and on either phase's windows.
Reads `go tool trace -d=parsed`; inside the phase's windows (from run.py's TAG.json) n(t) = goroutines Running, exact from the trace's
state transitions. Each 100 Hz CPU sample taken while n run stands for 10 ms of CPU and 10/n ms of wall; an operation's wall time is the
sum over its samples, scaled so the samples' CPU agrees with the trace's. Rules: first match anywhere in the stack, leaf first."""
import sys, json, subprocess, collections, bisect
O, T, PH = sys.argv[1:4]; SEL = sys.argv[4] if len(sys.argv) > 4 else "all"; J = json.load(open(f"{O}/{T}.json"))
if SEL != "all": J["gens"] = [g for i, g in enumerate(J["gens"]) if str(i) in SEL.split(",")]
W = sorted(tuple(g[PH]) for g in J["gens"]); C = int(sys.argv[5]) if len(sys.argv) > 5 else 32; NT = len(J["gens"])
TOK = sum((g["n"] - 1) if PH == "decode" else 1 for g in J["gens"])  # decode: tokens after the first; prefill: first tokens
RULES = [
    ("moe: expert activation (gptOssExpertAct)", ("cpuengine.gptOssExpertAct",)),
    ("moe: fold (gptOssAccum)", ("cpuengine.gptOssAccum",)),
    ("moe: routing", ("cpuengine.gptOssRoute", "cpuengine.TopK", "cpuengine.SoftmaxF32")),
    ("moe: gather, scatter, down bias", ("runtime.memmove&cpuengine.(*Engine).GptOssMoEBatch", "cpuengine.AddBias&cpuengine.(*Engine).GptOssMoEBatch")),
    ("the trace itself", ("runtime.makeTraceFrames", "runtime.dumpStacksRec", "runtime.traceAdvance", "traceLocker", "runtime.(*traceMap)")),
    ("gc", ("runtime.gcBgMarkWorker", "runtime.gcAssist", "runtime.bgsweep", "runtime.gcDrain")),
    ("attn: softmax exp", ("attn.SoftmaxExp", "attn.softmaxExp", "math.archExp&attn.", "math.Exp&attn.")),
    ("attn: K.Q product (reads K)", ("attn.qkAcc", "attn.MatmulQK", "attn.qk", "attn.dotK", "linalg.(*Workspace)&attn")),
    ("attn: P.V product (reads V)", ("attn.avAcc", "attn.MatmulAV", "attn.av", "attn.accumV")),
    ("attn: rest", ("attn.", "cpuengine.attendTileFused", "cpuengine.(*kvAttend)", "cpuengine.AttendBatched", "cpuengine.attend", "cpuengine.Attend")),
    ("activation", ("elem.SwiGLU", "elem.swiglu", "elem.GeGLU", "elem.geglu", "cpuengine.Swiglu", "cpuengine.activateRows", "elem.siluF64")),
    ("matmul: quantize the activations", ("linalg.quantize", "linalg.Quantize", "linalg.maxAbsF32", "linalg.q4kActSums")),
    ("matmul: int8 weights (LM head table)", ("linalg.w8a8", "linalg.MatmulBTW8A8", "linalg.matmulBTW8A8", "linalg.dotI8", "linalg.matmulW8A8")),
    ("matmul: int4 weights", ("linalg.w4a8", "linalg.matmulBTW4A8", "linalg.MatmulBTW4A8", "linalg.dotW4A8", "linalg.unpackW4A8")),
    ("matmul: Q4_K / Q5_K / Q6_K weights", ("Q4K", "Q5K", "Q6K", "matmulKQuant", "q4kTile", "q5kTile", "q6kTile", "kqTiled", "kqInterleave")),
    ("rope", ("Rope", "rope", "RoPE")), ("norm", ("Norm", "norm")), ("residual", ("AddResidual", "Residual")),
    ("sampling / head argmax", ("sampling.", "Argmax", "argmax")),
    ("fan-out start and stop", ("runtime.schedule", "runtime.newproc", "runtime.mcall", "runtime.goready", "runtime.ready", "runtime.wakep", "parallelSpawnCols", "sync.(*WaitGroup)", "runtime.park_m", "runtime.futex")),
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
def seg(a, b, n):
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
print(f"== {T} {PH} gens {SEL}: wall {wall:.3f} s over {len(W)} windows ({TOK} tokens: {1000 * wall / TOK:.2f} ms each), running goroutines {cpu / wall:.2f} on average, CPU {cpu:.2f} s, idle below {C}: {100 * unused / (C * wall):.0f}% of {C} threads; {spawns} goroutines started, {len(samp)} samples")
bands = [(0, 0), (1, 1), (2, 7), (8, 15), (16, 31), (32, 99)]
print("  wall share by goroutines running: " + " | ".join(f"{a if a == b else f'{a}-{b}' if b < 99 else '9+'}: {100 * sum(v for n, v in H.items() if a <= n <= b) / 1e9 / wall:.1f}%" for a, b in bands))
R = collections.defaultdict(list)
for n, fr in samp: R[region(fr)].append(n)
k = cpu / (0.01 * len(samp)) if samp else 0
print(f"  sample scale {k:.3f} (1 = the samples and the trace agree on CPU time); wall with nothing running {1000 * H[0] / 1e9:.1f} ms")
print(f"  {'operation':40s} {'wall s':>8s} {'wall%':>6s} {'ms/token':>9s} {'CPU s':>8s} {'mean run':>8s} {'p50 n':>5s}")
out = {}
for r, ns in sorted(R.items(), key=lambda x: -sum(1 / n for n in x[1])):
    c = 0.01 * k * len(ns); w = sum(0.01 * k / n for n in ns); out[r] = dict(wall=w, cpu=c, ms_tok=1000 * w / TOK, p50=sorted(ns)[len(ns) // 2])
    if w / wall >= 0.005: print(f"  {r[:40]:40s} {w:8.3f} {100 * w / wall:5.1f}% {1000 * w / TOK:9.2f} {c:8.2f} {c / w:8.1f} {sorted(ns)[len(ns) // 2]:5d}")
print(f"  sum of the operations' wall {sum(v['wall'] for v in out.values()):.3f} s ({100 * sum(v['wall'] for v in out.values()) / wall:.0f}% of the windows)")
json.dump(dict(tag=T, phase=PH, gens=SEL, wall=wall, tokens=TOK, cpu=cpu, unused=unused, hist={str(n): v / 1e9 for n, v in H.items()}, ops=out, scale=k, spawns=spawns), open(f"{O}/{T}.{PH}.{SEL.replace(',', '')}.ops.json", "w"), indent=1)
