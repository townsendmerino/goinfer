#!/usr/bin/env python3
import re, subprocess
out = subprocess.run(["top", "-l", "2", "-s", "3", "-n", "0"], capture_output=True, text=True).stdout
idle = re.findall(r"CPU usage: [\d.]+% user, [\d.]+% sys, ([\d.]+)% idle", out)
print(round(100 - float(idle[-1]), 1) if len(idle) >= 2 else 100)
