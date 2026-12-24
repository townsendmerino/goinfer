"""The workload that showed the slow clock: llama-server reading new prompts on the CPU, GPU hidden. Logs clock, power and temperature.
Reads only; changes no setting. About 70 s."""
import glob, json, os, random, subprocess, threading, time, urllib.request
W = os.path.dirname(os.path.abspath(__file__)); rd = lambda p: open(p).read().strip()
B = os.path.expanduser("~/goinfer-bench/peers/llama.cpp-v1.2.0/build-cuda/bin/llama-server"); G = os.path.expanduser("~/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf")
hw = next(os.path.dirname(p) for p in glob.glob("/sys/class/hwmon/hwmon*/name") if rd(p) == "k10temp")
temps = sorted(glob.glob(hw + "/temp*_input")); rapl = "/sys/class/powercap/intel-rapl:0/energy_uj"; random.seed(1)
def stat():
    return [(sum(v), v[3] + v[4]) for v in ([int(x) for x in l.split()[1:9]] for l in open("/proc/stat") if l.startswith("cpu") and l[3].isdigit())]
def snap():
    return time.time(), int(rd(rapl)), [float(l.split(":")[1]) for l in open("/proc/cpuinfo") if l.startswith("cpu MHz")], [int(rd(p)) / 1000 for p in temps], stat()
out = open(W + "/samples-prompt.tsv", "w"); print(f"{'threads':>7} | busy | clock MHz at 0.5 1 2 4 8 s        | median | power W median (max) | peak Tctl | prompts, tokens/s", flush=True)
for n in (16, 8, 12, 32, 16):
    p = subprocess.Popen([B, "-m", G, "--host", "127.0.0.1", "--port", "18099", "-ngl", "0", "-c", "4096", "-np", "1", "-t", str(n), "-tb", str(n)], env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try: urllib.request.urlopen("http://127.0.0.1:18099/health", timeout=1); break
            except Exception: time.sleep(0.2)
        time.sleep(1.5); end = time.time() + 9; done = [0, 0, 0.0]
        def work():
            while time.time() < end:
                body = {"prompt": [random.randrange(1000, 100000) for _ in range(3000)], "n_predict": 1, "cache_prompt": False}
                r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18099/completion", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=60))
                done[0] += 1; done[1] += r["timings"]["prompt_n"]; done[2] += r["timings"]["prompt_ms"]
        th = threading.Thread(target=work); a = snap(); t0 = a[0]; th.start(); s = []
        while time.time() < end:
            time.sleep(0.25); b = snap(); u = [1 - (y[1] - x[1]) / max(1, y[0] - x[0]) for x, y in zip(a[4], b[4])]; busy = sum(u)
            s.append((b[0] - t0, busy, sum(m * w for m, w in zip(b[2], u)) / max(busy, .01), (b[1] - a[1]) / 1e6 / (b[0] - a[0]), b[3][0])); a = b
            out.write("\t".join(map(str, [n, *[round(x, 2) for x in s[-1]]])) + "\n"); out.flush()
        th.join(); med = lambda i: sorted(x[i] for x in s[2:])[len(s[2:]) // 2]; at = lambda x: round(min(s, key=lambda q: abs(q[0] - x))[2])
        print(f"{n:7} | {med(1):4.1f} | {' '.join(f'{at(x):5}' for x in (.5, 1, 2, 4, 8)):31} | {med(2):6.0f} | {med(3):6.0f} ({max(x[3] for x in s):.0f})         | {max(x[4] for x in s):6.0f} C  | {done[0]}, {1000 * done[1] / max(done[2], 1):.0f}", flush=True)
    finally: p.terminate(); p.wait()
