#!/usr/bin/env python3
"""rsswatch.py [--nothp] CMD... — run CMD (optionally with transparent huge pages off for the process), sample
/proc/PID/status and smaps_rollup, report the peak RSS and what it was made of."""
import ctypes, subprocess, sys, time
args = sys.argv[1:]; nothp = False
if args[0] == '--nothp': nothp = True; args = args[1:]
def pre():
    if nothp: ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)  # PR_SET_THP_DISABLE
import os
out = open(os.environ.get('RSSWATCH_OUT', '/dev/null'), 'w')
p = subprocess.Popen(args, stdout=out, stderr=subprocess.STDOUT, preexec_fn=pre)
best = None; mx = {}; huge = 0
while p.poll() is None:
    try:
        d = {}
        for line in open(f'/proc/{p.pid}/status'):
            k, _, v = line.partition(':')
            if k in ('VmRSS', 'RssAnon', 'RssFile', 'VmHWM', 'Threads'):
                d[k] = int(v.split()[0])
        for line in open(f'/proc/{p.pid}/smaps_rollup'):
            if line.startswith('AnonHugePages:'): d['AHP'] = int(line.split()[1])
        for k, v in d.items(): mx[k] = max(mx.get(k, 0), v)
        if 'VmRSS' in d and (best is None or d['VmRSS'] > best['VmRSS']): best = d
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        break
    time.sleep(0.03)
f = lambda kb: f"{kb/1024:.1f}"
print(f"peak RSS {f(best['VmRSS'])} MiB (anon {f(best['RssAnon'])}, file {f(best['RssFile'])}, huge pages {f(best.get('AHP', 0))}) threads {best['Threads']}")
