"""Step up the busy cores and log clock, temperature and CPU power. Reads only; changes no setting. About 70 s."""
import glob, os, subprocess, sys, time
W = os.path.dirname(os.path.abspath(__file__)); rd = lambda p: open(p).read().strip()
subprocess.run(["gcc", "-O2", "-pthread", "-o", W + "/memburn", W + "/memburn.c"], check=True)
hw = next(os.path.dirname(p) for p in glob.glob("/sys/class/hwmon/hwmon*/name") if rd(p) == "k10temp")
temps = [(rd(p.replace("_input", "_label")), p) for p in sorted(glob.glob(hw + "/temp*_input"))]
rapl = [(rd(p + "/name"), p + "/energy_uj") for p in sorted(glob.glob("/sys/class/powercap/intel-rapl:*")) if os.access(p + "/energy_uj", os.R_OK)]
sib = {rd(f"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list") for i in range(16)}
print("cpus 0-15 are", len(sib), "physical cores; power counters", [n for n, _ in rapl], "; boost", rd("/sys/devices/system/cpu/cpufreq/boost"), flush=True)
def snap(n):
    m = [float(l.split(":")[1]) for l in open("/proc/cpuinfo") if l.startswith("cpu MHz")]
    return time.time(), [int(rd(p)) for _, p in rapl], sum(m[:n]) / max(n, 1), [int(rd(p)) / 1000 for _, p in temps]
out = open(W + "/samples-mem.tsv", "w")
print("temps:", [n for n, _ in temps]); print(f"{'work':4} {'cores':>5} | clock MHz at 0.25 0.5 1 2 3 5 s        | steady MHz | package W first 0.5 s, steady | peak Tctl | peak chiplets")
for work, n in [("read", 4), ("read", 8), ("read", 16), ("read", 32), ("copy", 16), ("mix", 8), ("mix", 16), ("mix", 32)]:
    time.sleep(2.5); p = subprocess.Popen([W + "/memburn", str(n), "5", work], stderr=subprocess.PIPE, text=True); t0 = time.time(); a = snap(n); s = [a]
    while p.poll() is None:
        time.sleep(0.25); s.append(snap(n))
        d = s[-1][0] - s[-2][0]; w = [(x - y) / 1e6 / d for x, y in zip(s[-1][1], s[-2][1])]
        out.write("\t".join(map(str, [work, n, round(s[-1][0] - t0, 2), round(s[-1][2]), *[round(x, 1) for x in w], *s[-1][3]])) + "\n"); out.flush()
    at = lambda x: round(min(s[1:], key=lambda q: abs(q[0] - t0 - x))[2]); k = [q for q in s if 2.5 <= q[0] - t0 <= 4.9]
    W1 = lambda q, r: (r[1][0] - q[1][0]) / 1e6 / (r[0] - q[0]) if rapl else float("nan")
    e = min(s[1:], key=lambda q: abs(q[0] - t0 - 0.5))
    print(f"{work:4} {n:5} | {' '.join(f'{at(x):5}' for x in (0.25, .5, 1, 2, 3, 4.8)):40} | {sum(q[2] for q in k) / len(k):10.0f} | {W1(s[0], e):8.0f} {W1(k[0], k[-1]):8.0f}             | {max(q[3][0] for q in s):6.0f} C  | {[round(max(q[3][i] for q in s)) for i in range(1, len(temps))]} | {p.stderr.read().strip()} GB/s", flush=True)
