#!/usr/bin/env python3
"""KS0M cell gate (registered 2026-12-01): AC power, no thermal warning, all CPUs busy <= 10% over 3 s, waiting up to 300 s.
Prints one GATE line; exit 0 pass, 75 void."""
import re, subprocess, sys, time
def sh(*a): return subprocess.run(a, capture_output=True, text=True).stdout
def busy():
    out = sh("top", "-l", "2", "-s", "3", "-n", "0")
    idle = re.findall(r"CPU usage: [\d.]+% user, [\d.]+% sys, ([\d.]+)% idle", out)
    return round(100 - float(idle[-1]), 1) if len(idle) >= 2 else None
label = sys.argv[1] if len(sys.argv) > 1 else "cell"
ac = "AC Power" in sh("pmset", "-g", "batt")
therm = sh("pmset", "-g", "therm")
warn = "No thermal warning level has been recorded" not in therm or "No performance warning level has been recorded" not in therm
t0 = time.time(); b = busy()
while (b is None or b > 10) and time.time() - t0 < 300:
    time.sleep(5); b = busy()
load = sh("sysctl", "-n", "vm.loadavg").strip()
ok = ac and not warn and b is not None and b <= 10
print(f"GATE {label} {time.strftime('%H:%M:%S')} {'PASS' if ok else 'VOID'} busy={b}% waited={time.time()-t0:.0f}s ac={ac} thermwarn={warn} loadavg={load}", flush=True)
sys.exit(0 if ok else 75)
