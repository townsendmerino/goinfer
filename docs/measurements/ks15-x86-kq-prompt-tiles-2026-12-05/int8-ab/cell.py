#!/usr/bin/env python3
"""cell.py TAG OUT BIN MODEL DEPTH REPS DECODE [CAP]: one process of TestKS0_attribution; appends a JSON row to OUT/cells.jsonl. KS11's validity rules; peak RSS from wait4."""
import os, sys, subprocess, time, json
K = os.path.expanduser("~/goinfer-bench/ks"); _a = sys.argv[1:]; sys.argv = ["peer.py", "lib", _a[1]]
exec(open(K + "/ks10/peer.py").read().split("T0 = time.time()")[0])
tag, OUT, binp, model, depth, reps, dec = _a[:7]; cap = _a[7] if len(_a) > 7 else ""; OUT = os.path.abspath(OUT); binp = os.path.abspath(binp)
M = {"0.5B": "$HOME/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf=int4", "1.5B": "$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf=int4",
     "phi3-mini": "$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf=q4k", "1.5B-int8": "$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf=int8"}[model]
while True:
    i, l = idle(), load1()
    if i >= 97 and l <= 8: break
    time.sleep(1)
b0 = boost()
if b0 != 0: print(f"STOP {tag}: boost is on"); sys.exit(3)
env = dict(os.environ, GOINFER_MEASURE_TESTS="1", KS0_MODELS=f"{model}={M}", KS0_DEPTHS=depth, KS0_DECODE=dec, KS0_REPS=reps)
if cap: env["KS0_ATTN_CAP"] = cap
mem = memav(); c = Clock(); t0 = time.time(); sw = 0; out = f"{OUT}/{tag}.out"; tt = []; dw = []; wins = []
p = subprocess.Popen([binp, "-test.run", "^TestKS0_attribution$", "-test.v", "-test.timeout", "15m"], env=env, cwd=K + "/ks14-wt/decoder", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
with open(out, "w") as f:
    for line in p.stdout:
        f.write(line)
        if ": ttft " in line:
            n = time.perf_counter(); ms = float(line.split("ttft ")[1].split()[0]); d = float(line.split("decode wall ")[1].split()[0]); tt.append(ms); dw.append(d); wins.append((n - (ms + d * int(dec)) / 1e3, n)); sw = max(sw, status(p.pid)[1])
_, st_, ru = os.wait4(p.pid, 0); c.run_ = False; b1 = boost(); rc = os.waitstatus_to_exitcode(st_)
v = [x for x, y in (("boost", b1 != 0), (f"rc{rc}", rc != 0), ("norows", len(tt) != int(reps)), ("swap", sw > 0)) if y]
r = dict(tag=tag, bin=os.path.basename(binp), model=model, depth=int(depth), cap=cap, ttft=tt, dec=dw, rss=ru.ru_maxrss // 1024, swap=sw, idle=i, load1=l, memav=mem, void=v, clk=c.over(wins))
open(OUT + "/cells.jsonl", "a").write(json.dumps(r) + "\n")
print(f"{time.strftime('%T')} {tag:28s} ttft {[round(x) for x in tt]} dec {[round(x, 1) for x in dw]} rss {r['rss']} clk {r['clk'] and r['clk']['ghz']} {'VOID ' + str(v) if v else ''} {time.time() - t0:.0f}s", flush=True)
