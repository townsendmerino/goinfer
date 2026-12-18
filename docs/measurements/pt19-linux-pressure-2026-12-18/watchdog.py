#!/usr/bin/env python3
"""PT19 watchdog (Linux): watchdog.py HOG_PIDFILE STOPFILE LOG END_EPOCH.
Twice a second: kills the hog (SIGKILL) when system MemAvailable falls under 20 GB, free disk on the home volume falls
under 20 GB, a reading fails, or END_EPOCH has passed, and logs why. Runs until STOPFILE exists."""
import os, re, signal, sys, time
hpf, stopf, log, end = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
MEM_MIN_GB, DISK_MIN_GB = 20, 20
def logl(s):
    with open(log, "a") as f: f.write(f"{time.strftime('%H:%M:%S')} {s}\n")
logl(f"WATCHDOG armed: kill the hog at MemAvailable < {MEM_MIN_GB} GB, free disk < {DISK_MIN_GB} GB, or after {time.strftime('%H:%M:%S', time.localtime(end))}")
while not os.path.exists(stopf):
    time.sleep(0.5)
    try:
        mem = int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read()).group(1)) * 1024 / 1e9
        s = os.statvfs(os.path.expanduser("~")); disk = s.f_bavail * s.f_frsize / 1e9
    except Exception as e:
        logl(f"WATCHDOG read failed: {e!r}; killing the hog to be safe"); mem = disk = 0
    if mem < MEM_MIN_GB or disk < DISK_MIN_GB or time.time() > end:
        try:
            pid = int(open(hpf).read().strip())
            if "hog.py" not in open(f"/proc/{pid}/cmdline").read(): continue
            os.kill(pid, signal.SIGKILL); os.remove(hpf)
            logl(f"WATCHDOG KILL hog pid {pid}: MemAvailable {mem:.1f} GB, free disk {disk:.1f} GB")
        except (OSError, ValueError):
            pass
