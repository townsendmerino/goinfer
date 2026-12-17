#!/usr/bin/env python3
"""PT19 sampler: sampler.py HOSTMEM HEALTH_URL OUT_TSV STOPFILE STEPFILE SERVER_PIDFILE HOG_PIDFILE.
One row a second (on the second, not drifting) until STOPFILE exists: the step, the kernel pressure level, both
vm.compressor.swapper.*_pressure counters and vm_stat's swapins/swapouts (pages of 16 KiB), swap used, free disk,
reclaimable memory, the server's and the hog's footprint, and /health's status, halted, halt_reason and swap_guard_tripped.
A field it could not read is written as NA and counted in read_fails."""
import json, os, re, subprocess, sys, time, urllib.request
hm, hurl, out, stopf, stepf, spf, hpf = sys.argv[1:8]
COLS = ["t", "epoch", "step", "pressure_level", "swapins_pressure", "swapouts_pressure", "vm_swapins", "vm_swapouts",
        "swap_used_mib", "free_disk_gib", "reclaimable_mib", "server_footprint_mib", "hog_footprint_mib",
        "health_status", "halted", "halt_reason", "swap_guard_tripped", "read_fails"]
def rd(p):
    try: return open(p).read().strip()
    except OSError: return ""
def run(*a, timeout=3):
    return subprocess.run(a, capture_output=True, text=True, timeout=timeout).stdout
def footprint(pid):
    if not pid: return "-"
    try:
        m = re.search(r"phys_footprint (\d+)", run(hm, "-pid", pid))
        return f"{int(m.group(1))/1048576:.0f}" if m else "-"
    except Exception: return "NA"
with open(out, "a", buffering=1) as f:
    f.write("\t".join(COLS) + "\n")
    t0 = int(time.time()) + 1
    k = 0
    while not os.path.exists(stopf):
        time.sleep(max(0.0, t0 + k - time.time())); k += 1
        r = {c: "NA" for c in COLS}; r["epoch"] = f"{time.time():.3f}"; r["t"] = time.strftime("%H:%M:%S"); r["step"] = rd(stepf) or "?"
        try:
            v = run("sysctl", "-n", "kern.memorystatus_vm_pressure_level", "vm.compressor.swapper.swapins_pressure",
                    "vm.compressor.swapper.swapouts_pressure", "vm.swapusage").splitlines()
            r["pressure_level"], r["swapins_pressure"], r["swapouts_pressure"] = v[0], v[1], v[2]
            r["swap_used_mib"] = re.search(r"used = ([\d.]+)M", v[3]).group(1)
        except Exception: pass
        try:
            vs = run("vm_stat")
            r["vm_swapins"] = re.search(r"Swapins:\s+(\d+)", vs).group(1); r["vm_swapouts"] = re.search(r"Swapouts:\s+(\d+)", vs).group(1)
        except Exception: pass
        try:
            s = os.statvfs(os.path.expanduser("~")); r["free_disk_gib"] = f"{s.f_bavail*s.f_frsize/(1<<30):.1f}"
        except Exception: pass
        try: r["reclaimable_mib"] = run(hm, "-reclaimable", "-mb").strip() or "NA"
        except Exception: pass
        r["server_footprint_mib"] = footprint(rd(spf)); r["hog_footprint_mib"] = footprint(rd(hpf) if os.path.exists(hpf) else "")
        try:
            h = json.load(urllib.request.urlopen(hurl, timeout=0.8))
            r["health_status"], r["halted"] = str(h.get("status")), str(h.get("halted")).lower()
            r["halt_reason"] = str(h.get("halt_reason")).replace("\t", " "); r["swap_guard_tripped"] = str(h.get("swap_guard_tripped")).lower()
        except Exception: pass
        r["read_fails"] = str(sum(1 for c in COLS[:-1] if r[c] == "NA"))
        f.write("\t".join(r[c] for c in COLS) + "\n")
