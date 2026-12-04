#!/usr/bin/env python3
"""peer.py MODE OUTDIR: goinfer / llama.cpp / Ollama on the CPU, first token and decode from the same request. MODE: smoke | window.
Server commands, payloads, prompts, stream parser and token gate are scripts/bench_peer.py's own, imported from a clean worktree; this file adds the time to the
first token, the width settings, the clock sampler and the cell order. One server process a cell. The GPU is hidden from every engine."""
import glob, json, os, signal, statistics as st, subprocess, sys, threading, time
HOME = os.path.expanduser("~"); K = HOME + "/goinfer-bench/ks"; MODE, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True)
os.environ.update(GOINFER_SERVE_CPU=K + "/ks10/serve-2fe047e5d", GOINFER_SERVE=K + "/ks10/serve-2fe047e5d", OLLAMA_BIN=HOME + "/ollama-0325/bin/ollama",
                  OLLAMA_MODELS=HOME + "/ollama-0325/models", LLAMACPP_BIN=HOME + "/mycode/peers/llama.cpp/build/bin/llama-server",
                  BENCH_QUANT_OVERRIDE="phi3-mini=default,G20=default", BENCH_SERVE_LOG_DIR=OUT + "/serve-logs", CUDA_VISIBLE_DEVICES="-1")
os.environ.pop("LD_LIBRARY_PATH", None); os.environ.pop("GOMAXPROCS", None)
ARGS = sys.argv[3:]
sys.argv = ["bench_peer.py", OUT + "/unused.json"]; sys.path.insert(0, K + "/peer-wt/scripts")
import bench_peer as bp
CFG = bp.CONFIGS["greedy"]; DEF = {"goinfer": 32, "llamacpp": 16, "ollama": 16}
DEPTHS = {"0.5B": {128: 4, 512: 3, 3900: 1}, "1.5B": {128: 4, 512: 3, 3900: 1}, "phi3-mini": {128: 3, 512: 1, 3900: 1}, "7B": {128: 3, 512: 2}, "G20": {128: 3}}
def rd(p):
    with open(p) as f: return f.read()
boost = lambda: int(rd("/sys/devices/system/cpu/cpufreq/boost"))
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
class Clock(threading.Thread):
    def __init__(s): super().__init__(daemon=True); s.ticks = []; s.run_ = True; s.start()
    def run(s):
        a = stat(); t = time.perf_counter()
        while s.run_:
            time.sleep(0.25); b = stat(); n = time.perf_counter(); m = [float(l.split(":")[1]) for l in rd("/proc/cpuinfo").splitlines() if l.startswith("cpu MHz")]
            w = [max(0, 1 - (y[1] - x[1]) / max(1, y[0] - x[0])) for x, y in zip(a, b)]
            if sum(w) > 0: s.ticks.append((t, n, sum(w), sum(x * y for x, y in zip(w, m)) / sum(w) / 1000))
            a, t = b, n
    def over(s, wins):  # ticks whose middle lies in a window and that have more than 4 CPUs busy
        k = [(b, g) for t0, t1, b, g in s.ticks if b > 4 and any(x <= (t0 + t1) / 2 <= y for x, y in wins)]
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
def gpu_pids():
    o = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout
    return [int(x) for x in o.split() if x.isdigit()]
SEQ = [0]
def uniq():  # constant token length, different on every request of the run, at the front of the prompt: no prompt cache can serve it
    SEQ[0] += 1; return f"Session {SEQ[0]:04d}. "
def cell(tag, eng, model, width, depths, want_boost):
    """width None: the engine's own default."""
    path, otag = bp.MODELS[model]; t = time.time()
    while True:
        i, l = idle(), load1()
        if i >= 97 and l <= 8: break
        if time.time() - t > 300: print(f"VOID {tag} never quiet: idle {i:.1f} load {l}", flush=True); return None
        time.sleep(1)
    rec = dict(tag=tag, engine=eng, model=model, width=width or "default", start=time.strftime("%FT%T%z"), idle=round(i, 1), load1=l, memavail_mib=memav(), boost=boost(),
               governor=rd("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").strip(), max_khz=int(rd("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq")), rows={}, void=[])
    if rec["boost"] != want_boost: print(f"STOP boost reads {rec['boost']}, want {want_boost}", flush=True); sys.exit(3)
    env = dict(os.environ)
    if eng == "goinfer":
        q = bp.GOINFER_QUANT_OVERRIDE.get(model, "int4"); cmd = bp.goinfer_cmd(bp.SERVE["cpu"], path, "cpu", [] if q == "default" else ["-quant", q]); port, parse = bp.GPORT, bp.parse_openai
        url = f"http://127.0.0.1:{port}/v1/chat/completions"; mk = lambda p: bp.goinfer_payload(path, p, CFG)
        if width: env["GOMAXPROCS"] = str(width)
    elif eng == "llamacpp":
        cmd = bp.llamacpp_cmd(path, ["-ngl", "0"]) + (["-t", str(width)] if width else []); port, parse = bp.LPORT, bp.parse_openai
        url = f"http://127.0.0.1:{port}/v1/chat/completions"; mk = lambda p: bp.llamacpp_payload(p, CFG)
    else:
        cmd = [bp.OLLAMA, "serve"]; port, parse = bp.OPORT, bp.parse_ollama; env["OLLAMA_HOST"] = f"127.0.0.1:{port}"; url = f"http://127.0.0.1:{port}/api/chat"
        def mk(p):
            d = bp.ollama_payload(otag, p, CFG, "cpu")
            if width: d["options"]["num_thread"] = width
            return d
    rec["cmd"] = " ".join(cmd); swap = bp.SwapWatch(); log = open(f"{OUT}/{tag}.server.log", "wb"); proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=log, start_new_session=True); clk = Clock()
    try:
        swap.start(proc.pid)
        if not (bp.wait_llamacpp_ready(port, timeout=600) if eng == "llamacpp" else bp.wait_port(port, timeout=600)): raise RuntimeError("server did not come up")
        def ask(d):
            t0 = time.perf_counter(); iv, tf, tl, _, n = bp.post_stream(url, mk(uniq() + bp.prompt_for_depth(d, model)), parse); return t0, tf, tl, n, iv
        ask(128)  # warm-up, never read
        pre, dec = [], []
        for d, n in depths.items():
            R = [ask(d) for _ in range(n)]; toks = [r[3] for r in R]; gate = bp.token_gate(toks, 64)
            if gate["verdict"] == "void": rec["void"].append(f"tokens @{d}: {toks}")
            p, q = [(r[0], r[1]) for r in R], [(r[1], r[2]) for r in R]; pre += p; dec += q
            rec["rows"][d] = dict(ttft_ms=[round(1000 * (b - a), 1) for a, b in p], tok_s=[round((r[3] or r[4]) - 1) / (r[2] - r[1]) if r[2] else None for r in R], tokens=toks, clk_prefill=clk.over(p), clk_decode=clk.over(q))
        rec["clk_prefill"], rec["clk_decode"] = clk.over(pre), clk.over(dec); rec["hwm_mib"], rec["vmswap_mib"] = status(proc.pid)
        if set(kids(proc.pid)) & set(gpu_pids()): rec["void"].append("the server is on the GPU")
        if rec["vmswap_mib"] > 512: rec["void"].append("swapped")
    except Exception as e: rec["void"].append(f"{type(e).__name__}: {e}")
    finally:
        clk.run_ = False; rec["swap"] = swap.stop()
        if swap.void_reason(): rec["void"].append(swap.void_reason())
        try: os.killpg(proc.pid, signal.SIGTERM); proc.wait(timeout=30)
        except Exception:
            try: os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError: pass
        rec["end"] = time.strftime("%FT%T%z"); rec["boost_end"] = boost()
    if rec["boost_end"] != want_boost: rec["void"].append("boost changed inside the cell")
    if want_boost == 0:
        for k in ("clk_prefill", "clk_decode"):
            if rec.get(k) and rec[k]["ghz"] < 2.8: rec["void"].append(f"{k} {rec[k]['ghz']} GHz")
    with open(OUT + "/cells.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
    f1 = lambda v: "/".join(f"{x:.1f}" if x else "-" for x in v)
    print(f"CELL {tag} {rec['start'][11:19]}-{rec['end'][11:19]} idle {rec['idle']} load {l} boost {rec['boost']} {'VOID ' + '; '.join(rec['void']) if rec['void'] else 'ok'} | hwm {rec.get('hwm_mib')} MiB | clk prefill {rec.get('clk_prefill')} decode {rec.get('clk_decode')}", flush=True)
    for d, r in rec["rows"].items(): print(f"  @{d} ttft ms {f1(r['ttft_ms'])} | tok/s {f1(r['tok_s'])} | tokens {r['tokens']}", flush=True)
    return rec
E = ["goinfer", "llamacpp", "ollama"]; S = {"goinfer": "G", "llamacpp": "L", "ollama": "O"}
T0 = time.time(); el = lambda: f"{(time.time() - T0) / 60:.1f} min"
if MODE == "smoke":
    for m in ARGS or ["1.5B"]:
        for e in E: cell(f"smoke-{m}-{S[e]}", e, m, None, {d: 2 for d in (128, 512) if d in DEPTHS[m]}, boost())
    print("SMOKE END", el()); sys.exit()
assert MODE == "window"
best = {}
print("PHASE 1 of 2: width sweep on the 1.5B at 512 tokens", flush=True)
for e in E:
    res = {}
    for w in [None] + [x for x in (32, 16, 12) if x != DEF[e]]:
        r = cell(f"sweep-1.5B-{S[e]}{w or 'def'}", e, "1.5B", w, {512: 3}, 0)
        if r and not r["void"]: res[w] = st.median(r["rows"][512]["tok_s"]) / st.median(r["rows"][512]["ttft_ms"])
    b = max(res, key=res.get) if res else None
    best[e] = b if b is not None and (None not in res or res[b] / res[None] >= 1.03 ** 2) else None
    print(f"BEST {e}: {best[e] or 'default'} | score against default " + " ".join(f"{w or DEF[e]}:{v / res.get(None, v):.3f}" for w, v in res.items()), flush=True)
json.dump(best, open(OUT + "/best.json", "w"))
print(f"PHASE 2 of 2: five models, two passes each ({el()} so far)", flush=True)
redo = []
for i, m in enumerate(["1.5B", "0.5B", "phi3-mini", "7B", "G20"]):
    if time.time() - T0 > 95 * 60: print(f"NOT RUN {m}: past 95 minutes", flush=True); continue
    print(f"MODEL {i + 1} of 5: {m}, {el()}", flush=True)
    arms = [(e, None) for e in E] + ([(e, best[e]) for e in E if best[e]] if m in ("0.5B", "1.5B") else [])
    for p, order in ((1, arms), (2, arms[::-1])):
        for e, w in order:
            a = (f"{m}-{S[e]}{w or 'def'}-p{p}", e, m, w, DEPTHS[m], 0); r = cell(*a)
            if r is None or r["void"]: redo.append(a)
for a in redo:  # a void cell is run once more, at the end
    if time.time() - T0 > 105 * 60: print(f"NOT RE-RUN {a[0]}", flush=True); continue
    cell(a[0] + "r", *a[1:])
print("WINDOW END", el(), flush=True)
