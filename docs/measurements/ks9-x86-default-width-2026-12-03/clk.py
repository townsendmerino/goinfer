#!/usr/bin/env python3
"""clk.py TAG OUT -- argv...: run argv, sample /proc/cpuinfo 'cpu MHz' (the kernel's own aperf/mperf reading; no privilege) and /proc/stat every 0.5 s.
Tick clock = busy-weighted mean MHz over CPUs; a busy tick has more than 4 CPUs busy. Prints freq.py's line shape without power."""
import subprocess,sys,time,statistics as st,json
tag,out=sys.argv[1:3]; argv=sys.argv[4:]
def stat():
    r=[]
    for l in open('/proc/stat'):
        if l.startswith('cpu') and l[3].isdigit():
            v=[int(x) for x in l.split()[1:9]]; r.append((sum(v),v[3]+v[4]))
    return r
def mhz(): return [float(l.split(':')[1]) for l in open('/proc/cpuinfo') if l.startswith('cpu MHz')]
f=open(out,'w'); p=subprocess.Popen(argv,stdout=f,stderr=subprocess.STDOUT); a=stat(); ticks=[]
while p.poll() is None:
    try: p.wait(0.5)
    except subprocess.TimeoutExpired: pass
    b=stat(); m=mhz(); w=[max(0,1-(y[1]-x[1])/max(1,y[0]-x[0])) for x,y in zip(a,b)]; a=b
    if sum(w)>0: ticks.append((sum(w),sum(x*y for x,y in zip(w,m))/sum(w)/1000))
json.dump(ticks,open(out+'.clk','w'))
busy=[g for n,g in ticks if n>4]; un=[n for n,g in ticks if n>4]
if busy: print(f'{tag:18s} busy GHz median {st.median(busy):.2f} (min {min(busy):.2f} max {max(busy):.2f}) unhalted {st.median(un):.1f} | /proc/cpuinfo, {len(busy)} ticks')
else: print(tag,'no busy intervals')
sys.exit(p.returncode)
