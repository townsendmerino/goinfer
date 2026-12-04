#!/usr/bin/env python3
# runs argv as a child and prints its peak VmHWM and VmSwap (sampled every 0.1 s until it exits); exits with its status
import subprocess,sys,time
p=subprocess.Popen(sys.argv[1:]); h=s=0
while p.poll() is None:
    try:
        for l in open(f'/proc/{p.pid}/status'):
            if l.startswith('VmHWM'): h=max(h,int(l.split()[1]))
            if l.startswith('VmSwap'): s=max(s,int(l.split()[1]))
    except OSError: pass
    time.sleep(0.1)
print(f'MEM VmHWM_MiB={h/1024:.1f} VmSwap_kB={s}',flush=True); sys.exit(p.returncode)
