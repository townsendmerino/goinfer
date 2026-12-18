#!/usr/bin/env python3
"""PT19 sampler (Linux): sampler.py SLICE_CGROUP HEALTH_URL OUT_TSV STOPFILE STEPFILE SERVER_PIDFILE HOG_PIDFILE.
One row a second (on the second, not drifting) until STOPFILE exists. PSI avg10 for the system, the limited slice and the
server's own cgroup, and the highest over the server's cgroup, its ancestors and the system (what the guard judges);
/proc/vmstat's pswpin and pswpout (pages of 4 KiB), zswpout, and the zero-page counts that take swap without I/O; the server's io PSI and file refaults; swap used, by device; the slice's memory, swap and zswap;
the server's and the hog's VmRSS and VmSwap; MemAvailable, free disk, load; and /health.
A field it could not read is written as NA and counted in read_fails; '-' is a process that is not running."""
import json, os, re, sys, time, urllib.request
sl, hurl, out, stopf, stepf, spf, hpf = sys.argv[1:8]
CG = "/sys/fs/cgroup"
COLS = ["t", "epoch", "step", "sys_some", "sys_full", "slice_some", "slice_full", "srv_some", "srv_full", "max_some", "max_full",
        "pswpin", "pswpout", "zswpout", "swap_used_mib", "zram_used_mib", "disk_swap_used_mib",
        "slice_mem_mib", "slice_swap_mib", "slice_zswap_mib", "srv_rss_mib", "srv_vmswap_mib", "hog_rss_mib", "hog_vmswap_mib",
        "mem_available_mib", "free_disk_gb", "load1",
        "swpin_zero", "swpout_zero", "srv_io_some", "srv_refault_file", "health_status", "halted", "halt_reason", "swap_guard_tripped", "read_fails"]
def rd(p): return open(p).read().strip()
def psi(p):
    t = rd(p); return tuple(float(re.search(k + r" avg10=([\d.]+)", t).group(1)) for k in ("some", "full"))
def mib(v): return f"{v/1048576:.1f}"
def put(r, f):
    try: r.update(f())
    except Exception: pass
def proc(pf, who):
    try: pid = rd(pf); t = rd(f"/proc/{pid}/status")
    except OSError: return {f"{who}_rss_mib": "-", f"{who}_vmswap_mib": "-"}
    g = lambda k: f"{int(re.search(k + r':\s+(\d+)', t).group(1))/1024:.1f}" if k + ":" in t else "-"
    return {f"{who}_rss_mib": g("VmRSS"), f"{who}_vmswap_mib": g("VmSwap")}
def pressures():
    s = psi("/proc/pressure/memory"); r = {"sys_some": s[0], "sys_full": s[1]}
    c = psi(f"{sl}/memory.pressure"); r["slice_some"], r["slice_full"] = c
    rel = rd(f"/proc/{rd(spf)}/cgroup").split("::", 1)[1]; own = psi(f"{CG}{rel}/memory.pressure"); r["srv_some"], r["srv_full"] = own
    every = [s, own]
    while rel not in ("/", ""):
        rel = os.path.dirname(rel)
        if rel != "/": every.append(psi(f"{CG}{rel}/memory.pressure"))
    r["max_some"], r["max_full"] = max(x[0] for x in every), max(x[1] for x in every)
    return {k: f"{v:.2f}" for k, v in r.items()}
def vm():
    d = dict(l.split() for l in rd("/proc/vmstat").splitlines()); return {k: d[k] for k in ("pswpin", "pswpout", "zswpout", "swpin_zero", "swpout_zero")}
def swaps():
    z = o = 0
    for l in rd("/proc/swaps").splitlines()[1:]:
        f = l.split(); z, o = (z + int(f[3]), o) if f[0].startswith("/dev/zram") else (z, o + int(f[3]))
    m = dict(re.findall(r"^(\w+):\s+(\d+)", rd("/proc/meminfo"), re.M))
    return {"zram_used_mib": f"{z/1024:.1f}", "disk_swap_used_mib": f"{o/1024:.1f}", "mem_available_mib": f"{int(m['MemAvailable'])/1024:.0f}",
            "swap_used_mib": f"{(int(m['SwapTotal'])-int(m['SwapFree']))/1024:.1f}"}
def slice_():
    return {"slice_mem_mib": mib(int(rd(f"{sl}/memory.current"))), "slice_swap_mib": mib(int(rd(f"{sl}/memory.swap.current"))),
            "slice_zswap_mib": mib(int(rd(f"{sl}/memory.zswap.current")))}
def host():
    s = os.statvfs(os.path.expanduser("~")); return {"free_disk_gb": f"{s.f_bavail*s.f_frsize/1e9:.1f}", "load1": rd("/proc/loadavg").split()[0]}
def server():
    c = CG + rd(f"/proc/{rd(spf)}/cgroup").split("::", 1)[1]
    return {"srv_io_some": f"{psi(c + '/io.pressure')[0]:.2f}", "srv_refault_file": re.search(r"^workingset_refault_file (\d+)", rd(c + "/memory.stat"), re.M).group(1)}
def health():
    h = json.load(urllib.request.urlopen(hurl, timeout=0.8))
    return {"health_status": str(h["status"]), "halted": str(h["halted"]).lower(), "halt_reason": str(h["halt_reason"]).replace("\t", " "),
            "swap_guard_tripped": str(h["swap_guard_tripped"]).lower()}
with open(out, "a", buffering=1) as f:
    f.write("\t".join(COLS) + "\n"); t0 = int(time.time()) + 1; k = 0
    while not os.path.exists(stopf):
        time.sleep(max(0.0, t0 + k - time.time())); k += 1
        r = {c: "NA" for c in COLS}; r["epoch"] = f"{time.time():.3f}"; r["t"] = time.strftime("%H:%M:%S")
        put(r, lambda: {"step": rd(stepf) or "?"})
        for g in (pressures, vm, swaps, slice_, lambda: proc(spf, "srv"), lambda: proc(hpf, "hog"), host, server, health): put(r, g)
        r["read_fails"] = str(sum(1 for c in COLS[:-1] if r[c] == "NA")); f.write("\t".join(r[c] for c in COLS) + "\n")
