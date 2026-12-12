#!/usr/bin/env python3
"""status.py STATE NOW [DECISION]: overwrite ~/goinfer-status/rel27-x86-peers.md. UPDATED is Pacific time from `date`."""
import os, subprocess, sys
P = os.path.expanduser("~/goinfer-status/rel27-x86-peers.md")
t = subprocess.run(["date", "+%Y-%m-%d %H:%M:%S %Z"], capture_output=True, text=True, env=dict(os.environ, TZ="America/Los_Angeles")).stdout.strip()
state, now = sys.argv[1], sys.argv[2]; dec = sys.argv[3] if len(sys.argv) > 3 else "none"
open(P + ".tmp", "w").write(f"""STATE: {state}
UPDATED: {t}
ITEM: x86 CPU against llama.cpp at the v0.27.0 candidate a932c0499 (re-run of the 2026-12-05 comparison, boost off, same llama.cpp binary)
NOW: {now}
DECISION: {dec}
""")
os.replace(P + ".tmp", P)
