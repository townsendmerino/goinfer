#!/usr/bin/env python3
"""cell.py TAG OUTDIR WIDTH plain|trace|perf: one process of TestKS0_attribution on the 1.5B at 512 tokens, 3 passes, matmul width WIDTH
(the KS9 test-only width switch). Waits for 97% idle and a 1-minute load of 8 or less; records load, MemAvailable, boost; stamps every output line with
CLOCK_MONOTONIC ns (the clock of the Go trace and of perf record -k CLOCK_MONOTONIC). Writes TAG.out, TAG.json (windows, peaks) and the instrument's file."""
import os, sys, subprocess, time, json
tag, OUT, width, kind = sys.argv[1:5]; OUT = os.path.abspath(OUT); BIN = os.environ.get("KS9_BIN", os.path.join(OUT, "dec.test"))
DEC = os.environ["KS9_DECODER_DIR"]  # a checkout's decoder/ (the test's cwd)
rd = lambda p: open(p).read()
def stat(): return [(sum(map(int, l.split()[1:])), int(l.split()[4]) + int(l.split()[5])) for l in rd("/proc/stat").splitlines() if l.startswith("cpu ")]
def idle(s=1.0):
    a = stat(); time.sleep(s); b = stat(); return 100 * sum(y[1] - x[1] for x, y in zip(a, b)) / max(1, sum(y[0] - x[0] for x, y in zip(a, b)))
load1 = lambda: float(rd("/proc/loadavg").split()[0])
memav = lambda: int(next(l for l in rd("/proc/meminfo").splitlines() if l.startswith("MemAvailable")).split()[1]) // 1024
def boost():
    try: return int(rd("/sys/devices/system/cpu/cpufreq/boost").strip())
    except OSError: return -1
def kids(pid):
    out, todo = [], [pid]
    while todo:
        p = todo.pop(); out.append(p)
        try: todo += [int(c) for t in os.listdir(f"/proc/{p}/task") for c in rd(f"/proc/{p}/task/{t}/children").split()]
        except OSError: pass
    return out
def status(pid):
    h = sw = 0
    for p in kids(pid):
        try: d = dict(l.split(":", 1) for l in rd(f"/proc/{p}/status").splitlines() if ":" in l); h += int(d["VmHWM"].split()[0]); sw += int(d["VmSwap"].split()[0])
        except (OSError, KeyError): pass
    return h // 1024, sw // 1024
t_wait = time.time()
while True:
    i, l = idle(), load1()
    if i >= 97 and l <= 8: break
    if time.time() - t_wait > 900: print(f"VOID {tag}: box never idle (idle {i:.1f}, load {l})"); sys.exit(3)
    time.sleep(1)
b0, mem0 = boost(), memav()
print(f"CELL {tag} start {time.strftime('%FT%T%z')} idle {i:.1f} load {l} MemAvailable {mem0} MiB boost {b0}", flush=True)
env = dict(os.environ, GOINFER_MEASURE_TESTS="1", KS0_MODELS="1.5B=$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf=int4", KS0_DEPTHS="512",
           KS0_DECODE="1", KS0_REPS="3", KS0_WIDTH=width)
cmd = [BIN, "-test.run", "^TestKS0_attribution$", "-test.v", "-test.timeout", "15m"]
if kind == "trace": cmd += ["-test.trace", f"{OUT}/{tag}.trace", "-test.cpuprofile", f"{OUT}/{tag}.cpu"]
if kind == "perf": cmd = ["perf", "record", "-q", "-e", "cycles:u,instructions:u", "-c", "1000000", "-k", "CLOCK_MONOTONIC", "-o", f"{OUT}/{tag}.perf.data", "--"] + cmd
p = subprocess.Popen(cmd, env=env, cwd=DEC, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); wins = []; peak = (0, 0); ttfts = []
with open(f"{OUT}/{tag}.out", "w") as f:
    for line in p.stdout:
        t = time.clock_gettime_ns(time.CLOCK_MONOTONIC); f.write(f"{t} {line}")
        if ": ttft " in line:
            ms = float(line.split("ttft ")[1].split(" ")[0]); wins.append((t - int(ms * 1e6), t)); ttfts.append(ms); peak = max(peak, status(p.pid))
            print(f"  {tag} ttft {ms:.1f} ms", flush=True)
        elif "linalg width" in line: print(f"  {tag} {line.strip()}", flush=True)
rc = p.wait(); b1 = boost()
json.dump(dict(tag=tag, width=int(width), kind=kind, rc=rc, boost=[b0, b1], wins=wins, ttft=ttfts, idle=i, load1=l, memav=mem0, peak=peak), open(f"{OUT}/{tag}.json", "w"))
void = [v for v, x in ((f"rc {rc}", rc != 0), ("no window", not wins), ("swapped", peak[1] > 0)) if x]
print(f"DONE {tag} rc {rc} boost {b0}->{b1} {'VOID ' + ', '.join(void) if void else 'ok'} VmHWM {peak[0]} MiB", flush=True)
sys.exit(3 if void else 0)
