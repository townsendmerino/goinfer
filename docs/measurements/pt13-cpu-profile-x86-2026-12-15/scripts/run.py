#!/usr/bin/env python3
"""run.py TAG OUTDIR MODEL DEPTH REPS DECODE plain|trace|split: one process of TestKS0_attribution (the ks16 profile method, run1.py,
made self-contained for a 4-core / 8-thread laptop). Each output line is stamped with CLOCK_MONOTONIC (the execution trace's clock).
From each "ttft X ms, decode wall Y ms/tok over N tokens" line it derives that generation's prefill window [end - decode - ttft,
end - decode] and decode window [end - decode, end]. trace adds -test.trace and -test.cpuprofile; split sets GOINFER_DECODE_TIMING=1
(the DECODE SPLIT lanes) and is not traced. A cell waits for CPU idle >= 97% and load1 <= 4 (half the 8 hardware threads) before it
starts and for the CPU package (coretemp) to cool to 60 C or below, and is VOID if load1 at its start was above 4 or the package above 60 C, the AC adapter reads offline at either end, the run failed or the process swapped."""
import os, sys, subprocess, time, json, threading, statistics as st, glob
tag, OUT, model, depth, reps, dec, kind = sys.argv[1:]; OUT = os.path.abspath(OUT); os.makedirs(OUT, exist_ok=True)
BIN = os.path.expanduser(os.environ.get("PT13_BIN", "~/goinfer-work/pt13/dec.test")); SRC = os.path.expanduser("~/goinfer-work/pt13-wt/decoder")  # PT13_BIN=dec-served.test: the served head default (served-head.patch)
M = {"0.5B": "$HOME/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf=int4", "1.5B": "$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf=int4",
     "7B": "$HOME/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf=int4"}[model]
HALF = os.cpu_count() // 2
def rd(p):
    with open(p) as f: return f.read()
ac = lambda: int(rd("/sys/class/power_supply/macsmc-ac/online"))
import glob as _g
PKG = [h for h in _g.glob("/sys/class/hwmon/hwmon*") if rd(h + "/name").strip() == "coretemp"][0] + "/temp1_input"
pkg = lambda: int(rd(PKG)) // 1000
COOL = 60
thr = lambda: int(rd("/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count"))
load1 = lambda: float(rd("/proc/loadavg").split()[0])
memav = lambda: int([l for l in rd("/proc/meminfo").splitlines() if l.startswith("MemAvailable")][0].split()[1]) // 1024
def stat():
    r = []
    for l in rd("/proc/stat").splitlines():
        if l.startswith("cpu") and l[3].isdigit():
            v = [int(x) for x in l.split()[1:9]]; r.append((sum(v), v[3] + v[4]))
    return r
def idle(s=1.0):
    a = stat(); time.sleep(s); b = stat(); return 100 * sum(y[1] - x[1] for x, y in zip(a, b)) / max(1, sum(y[0] - x[0] for x, y in zip(a, b)))
class Clock(threading.Thread):  # 4 Hz: busy CPUs and their busy-weighted mean clock from /proc/cpuinfo
    def __init__(s): super().__init__(daemon=True); s.ticks = []; s.run_ = True; s.start()
    def run(s):
        a = stat(); t = time.perf_counter_ns()
        while s.run_:
            time.sleep(0.25); b = stat(); n = time.perf_counter_ns(); m = [float(l.split(":")[1]) for l in rd("/proc/cpuinfo").splitlines() if l.startswith("cpu MHz")]
            w = [max(0, 1 - (y[1] - x[1]) / max(1, y[0] - x[0])) for x, y in zip(a, b)]
            if sum(w) > 0: s.ticks.append((t, n, sum(w), sum(x * y for x, y in zip(w, m)) / sum(w) / 1000, pkg(), thr()))
            a, t = b, n
    def over(s, wins, minbusy=0.5):
        k = [(b, g) for t0, t1, b, g, *_ in s.ticks if b > minbusy and any(x <= (t0 + t1) / 2 <= y for x, y in wins)]
        return dict(ticks=len(k), ghz=round(st.median(g for _, g in k), 2), min=round(min(g for _, g in k), 2), busy=round(st.median(b for b, _ in k), 1)) if k else None
def kids(pid):
    r = [pid]
    for p in glob.glob(f"/proc/{pid}/task/*/children"):
        try: r += [x for c in rd(p).split() for x in kids(int(c))]
        except OSError: pass
    return r
def status(pid):
    h = sw = 0
    for p in kids(pid):
        try: d = dict(l.split(":", 1) for l in rd(f"/proc/{p}/status").splitlines() if ":" in l); h += int(d["VmHWM"].split()[0]); sw += int(d["VmSwap"].split()[0])
        except (OSError, KeyError): pass
    return h // 1024, sw // 1024
t0 = time.time()
while True:
    i, l = idle(), load1()
    if i >= 97 and l <= HALF and pkg() <= COOL: break
    if time.time() - t0 > 900: break
    time.sleep(2)
a0 = ac(); T0C = pkg(); print(f"CELL {tag} start {time.strftime('%FT%T%z')} idle {i:.1f} load1 {l} package {T0C} C MemAvailable {memav()} MiB ac {a0}", flush=True)
env = dict(os.environ, GOINFER_MEASURE_TESTS="1", KS0_MODELS=f"{model}={M}", KS0_DEPTHS=depth, KS0_DECODE=dec, KS0_REPS=reps)
env.pop("GOINFER_DECODE_TIMING", None); env.pop("GOMAXPROCS", None)
if kind == "split": env["GOINFER_DECODE_TIMING"] = "1"
cmd = [BIN, "-test.run", "^TestKS0_attribution$", "-test.v", "-test.timeout", "40m"]
if kind == "trace": cmd += ["-test.trace", f"{OUT}/{tag}.trace", "-test.cpuprofile", f"{OUT}/{tag}.cpu"]
c = Clock(); p = subprocess.Popen(cmd, env=env, cwd=SRC, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
gens = []; peak = (0, 0); stop = [False]
def sampler():
    global peak
    while not stop[0]:
        s = status(p.pid); peak = (max(peak[0], s[0]), max(peak[1], s[1])); time.sleep(0.5)
threading.Thread(target=sampler, daemon=True).start()
with open(f"{OUT}/{tag}.out", "w") as f:
    for line in p.stdout:
        t = time.perf_counter_ns(); f.write(f"{t} {line}")
        if ": ttft " in line:
            ttft = float(line.split("ttft ")[1].split(" ")[0]); dw = float(line.split("decode wall ")[1].split(" ")[0]); n = int(line.split(" over ")[1].split(" ")[0])
            d0 = t - int(dw * (n - 1) * 1e6); gens.append(dict(ttft_ms=ttft, dec_ms_tok=dw, n=n, prefill=(d0 - int(ttft * 1e6), d0), decode=(d0, t)))
            print(f"  {tag} {line.split('depth=')[1].strip()}", flush=True)
        elif " SPLIT " in line: print(f"  {tag} {line.strip()[-160:]}", flush=True)
rc = p.wait(); stop[0] = True; c.run_ = False; a1 = ac()
ck = dict(prefill=c.over([g["prefill"] for g in gens]), decode=c.over([g["decode"] for g in gens]))
json.dump(dict(tag=tag, model=model, depth=int(depth), kind=kind, rc=rc, ac=[a0, a1], gens=gens, idle=i, load1=l, pkg_start=T0C, peak=peak, clock=ck, ticks=c.ticks), open(f"{OUT}/{tag}.json", "w"))
void = [v for v, x in ((f"load1 {l} above {HALF}", l > HALF), (f"package {T0C} C above {COOL} at start", T0C > COOL), ("AC offline", not (a0 and a1)), (f"rc {rc}", rc != 0), ("no generation", not gens), ("swapped", peak[1] > 0)) if x]
print(f"DONE {tag} rc {rc} {'VOID ' + ', '.join(void) if void else 'ok'} clock {ck} VmHWM {peak[0]} MiB", flush=True)
