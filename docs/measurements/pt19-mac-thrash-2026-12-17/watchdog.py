#!/usr/bin/env python3
"""PT19 watchdog: watchdog.py HOG_PIDFILE STOPFILE LOG.
Twice a second: kills the hog (SIGKILL) when system swap used reaches 8 GiB or free disk on the home volume falls under
20 GB, and logs why. Runs until STOPFILE exists. A kill does not end the run; the run script reads the log."""
import os, re, signal, subprocess, sys, time
hpf, stopf, log = sys.argv[1:4]
SWAP_MAX_MIB, DISK_MIN_GB = 8192, 20
def logl(s):
    with open(log, "a") as f: f.write(f"{time.strftime('%H:%M:%S')} {s}\n")
logl(f"WATCHDOG armed: kill the hog at swap used >= {SWAP_MAX_MIB} MiB or free disk < {DISK_MIN_GB} GB")
while not os.path.exists(stopf):
    time.sleep(0.5)
    try:
        sw = float(re.search(r"used = ([\d.]+)M", subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout).group(1))
        s = os.statvfs(os.path.expanduser("~")); disk = s.f_bavail * s.f_frsize / 1e9
    except Exception as e:
        logl(f"WATCHDOG read failed: {e!r}; killing the hog to be safe"); sw, disk = 1e9, 0
    if sw >= SWAP_MAX_MIB or disk < DISK_MIN_GB:
        try:
            pid = int(open(hpf).read().strip()); os.kill(pid, signal.SIGKILL)
            logl(f"WATCHDOG KILL hog pid {pid}: swap used {sw:.0f} MiB, free disk {disk:.1f} GB")
            os.remove(hpf)
        except (OSError, ValueError):
            pass
