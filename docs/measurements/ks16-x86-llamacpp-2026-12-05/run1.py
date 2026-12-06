#!/usr/bin/env python3
"""run1.py TAG OUTDIR MODEL DEPTH REPS trace|plain: one process of TestKS0_attribution, one generation of one token a rep; stamps every output line with the monotonic clock (the execution trace's own).
Starts at 97% idle and a 1-minute load of 8 or less; records boost, load, free memory, the clock over the run; VOID if boost is not 0 at both ends."""
import os, sys, subprocess, time, json
K = os.path.expanduser("~/goinfer-bench/ks"); _a = sys.argv[1:]; sys.argv = ["peer.py", "lib", _a[1]]
exec(open(K + "/ks16/peer.py").read().split("T0 = time.time()")[0])
tag, OUT, model, depth, reps, kind = _a; OUT = os.path.abspath(OUT)
M = {"0.5B": "$HOME/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf=int4", "1.5B": "$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf=int4",
     "phi3-mini": "$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf=q4k"}[model]
while True:
    i, l = idle(), load1()
    if i >= 97 and l <= 8: break
    time.sleep(1)
b0 = boost(); print(f"CELL {tag} start {time.strftime('%FT%T%z')} idle {i:.1f} load {l} MemAvailable {memav()} MiB boost {b0}", flush=True)
if b0 != 0 and os.environ.get("KS11_CHECK") != "1": print(f"STOP {tag}: boost is on"); sys.exit(3)
env = dict(os.environ, GOINFER_MEASURE_TESTS="1", KS0_MODELS=f"{model}={M}", KS0_DEPTHS=depth, KS0_DECODE="1", KS0_REPS=reps)
cmd = [K + "/ks16/dec.test", "-test.run", "^TestKS0_attribution$", "-test.v", "-test.timeout", "15m"]
if kind == "trace": cmd += ["-test.trace", f"{OUT}/{tag}.trace", "-test.cpuprofile", f"{OUT}/{tag}.cpu"]
c = Clock(); p = subprocess.Popen(cmd, env=env, cwd=K + "/ks16/src/decoder", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); wins = []; peak = (0, 0)
with open(f"{OUT}/{tag}.out", "w") as f:
    for line in p.stdout:
        t = time.perf_counter_ns(); f.write(f"{t} {line}")
        if ": ttft " in line:
            ms = float(line.split("ttft ")[1].split(" ")[0]); wins.append((t - int(ms * 1e6), t)); peak = max(peak, status(p.pid)); print(f"  {tag} {line.split('depth=')[1].split(', decode')[0]}", flush=True)
rc = p.wait(); c.run_ = False; b1 = boost(); json.dump(dict(tag=tag, model=model, depth=int(depth), kind=kind, rc=rc, boost=[b0, b1], wins=wins, idle=i, load1=l, peak=peak), open(f"{OUT}/{tag}.json", "w"))
void = [v for v, x in (("boost changed", b1 != b0), (f"rc {rc}", rc != 0), ("no window", not wins), ("swapped", peak[1] > 0)) if x]
print(f"DONE {tag} rc {rc} boost {b0}->{b1} {'VOID ' + ', '.join(void) if void else 'ok'} clock over the passes {c.over([(a / 1e9, b / 1e9) for a, b in wins])} VmHWM {peak[0]} MiB", flush=True)
