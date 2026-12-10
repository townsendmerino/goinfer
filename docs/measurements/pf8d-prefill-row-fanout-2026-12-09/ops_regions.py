#!/usr/bin/env python3
"""ops_regions.py TRACE CORES [json-out]: per operation of the batched prefill walk, its wall time and how many
goroutines run while it does, exactly, from a Go execution trace. The walker opens a trace region around every
operation ("op:N") and around the parts of the projections and the feed-forward block ("sub:..."), inside the
harness's "pfa-prefill" region; n(t), the goroutines Running, comes from the trace's state transitions. For a region
kind: wall = the time it is open, running = the integral of n(t) over that time / wall, idle = wall x max(0, CORES -
n), bound = wall - (CPU / CORES): what it would give back if its own CPU time were spread evenly over CORES, an upper
limit. CPU samples (100 Hz) taken on a goroutine inside a region are counted by leaf package, as a guide to what the
region's CPU is."""
import sys, json, subprocess, collections
T, C = sys.argv[1], int(sys.argv[2])
OPS = {1: "norm", 2: "proj q/k/v", 3: "qk norm", 4: "rope", 5: "attn temp", 6: "attention", 7: "out gate", 8: "proj o", 9: "ffn", 10: "residual"}
P = subprocess.Popen(["go", "tool", "trace", "-d=parsed", T], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1 << 20)
run = set(); last = None
opened = {}            # region type -> begin time (regions of one type do not nest)
wall = collections.Counter(); gsec = collections.Counter(); idle = collections.Counter(); calls = collections.Counter()
hist = collections.defaultdict(collections.Counter)  # region -> n -> ns
leaf = collections.defaultdict(collections.Counter); cur = None; passes = []
def advance(t):
    global last
    if last is not None and t > last and "pfa-prefill" in opened:
        n = len(run); d = t - last
        for r, b in opened.items():
            dd = t - max(last, b, opened["pfa-prefill"])
            if dd > 0: wall[r] += dd; gsec[r] += n * dd; idle[r] += max(0, C - n) * dd; hist[r][n] += dd
    last = t
def frame(l): return l.split(" @ ")[0].strip().replace("github.com/townsendmerino/", "").replace("aikit/v2/", "").replace("goinfer/internal/runtime/", "")
for l in P.stdout:
    if l[0] == "M":
        if cur is not None:
            fr = cur[1]; f = next((x for x in fr if not x.startswith("runtime.") and not x.startswith("internal/")), fr[0] if fr else "?")
            for r in cur[0]: leaf[r][f.split("(")[0] if f.startswith("runtime") else f] += 1
            cur = None
        if "StateTransition" in l and "GoID=" in l:
            t = int(l.split("Time=")[1].split(" ")[0]); advance(t)
            g = l.split("GoID=")[1].split(" ")[0]; a, b = l.split("GoID=")[1].split(" ")[1].split("->")
            if b == "Running": run.add(g)
            elif a == "Running": run.discard(g)
        elif "RegionBegin" in l or "RegionEnd" in l:
            t = int(l.split("Time=")[1].split(" ")[0]); advance(t); ty = l.split('Type="')[1].split('"')[0]
            if "RegionBegin" in l: opened[ty] = t; calls[ty] += 1
            else:
                b = opened.pop(ty, None)
                if ty == "pfa-prefill" and b is not None: passes.append((t - b) / 1e6)
        elif "StackSample" in l and "pfa-prefill" in opened and " G=-1 " not in l:
            cur = ([r for r in opened if r != "pfa-prefill"] or ["pfa-prefill (outside any operation)"], [])
    elif cur is not None and l[0] == "\t" and l[1] != "\t": cur[1].append(frame(l))
W = wall["pfa-prefill"] / 1e9
name = lambda r: OPS.get(int(r[3:]), r) if r.startswith("op:") else r
print(f"== {T}: {len(passes)} passes ({', '.join(f'{p:.0f}' for p in passes)} ms), wall {W:.3f} s, goroutines running {gsec['pfa-prefill'] / max(1, wall['pfa-prefill']):.2f} on average, idle below {C}: {100 * idle['pfa-prefill'] / (C * max(1, wall['pfa-prefill'])):.0f}%")
print(f"  {'region':22s} {'calls':>6s} {'wall s':>8s} {'wall%':>6s} {'running':>8s} {'idle CPU-s':>10s} {'idle%':>6s} {'bound s':>8s} {'bound%':>7s}   wall share at n = 1 | 2-3 | 4-{C - 1} | {C}+")
out = {}
tops = sum(wall[r] for r in wall if r.startswith("op:"))
for r in sorted(wall, key=lambda r: (not r.startswith("op:"), -wall[r])):
    if r == "pfa-prefill": continue
    w = wall[r] / 1e9; n = gsec[r] / wall[r]; bound = max(0, w - (gsec[r] / 1e9) / C)
    h = hist[r]; sh = lambda a, b: 100 * sum(v for k, v in h.items() if a <= k <= b) / wall[r]
    out[name(r)] = dict(calls=calls[r], wall=w, running=n, idle=idle[r] / 1e9, bound=bound)
    print(f"  {name(r)[:22]:22s} {calls[r]:6d} {w:8.3f} {100 * w / W:5.1f}% {n:8.2f} {idle[r] / 1e9:10.2f} {100 * idle[r] / max(1, idle['pfa-prefill']):5.1f}% {bound:8.3f} {100 * bound / W:6.1f}%   {sh(0, 1):4.0f} | {sh(2, 3):4.0f} | {sh(4, C - 1):4.0f} | {sh(C, 9999):4.0f}")
print(f"  operations cover {100 * tops / max(1, wall['pfa-prefill']):.1f}% of the passes' wall")
for r in sorted(leaf, key=lambda r: -sum(leaf[r].values())):
    tot = sum(leaf[r].values())
    if tot >= 20: print(f"  samples in {name(r)[:20]:20s} {tot:6d}: " + ", ".join(f"{f.split('/')[-1]} {100 * c / tot:.0f}%" for f, c in leaf[r].most_common(6)))
if len(sys.argv) > 3: json.dump(dict(trace=T, cores=C, passes=passes, wall=W, ops=out), open(sys.argv[3], "w"), indent=1)
