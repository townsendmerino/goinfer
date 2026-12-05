"""KS6 T4's registered grading: `kill <file>` (exit 1 unless both tiles reach 2.0x at M = 512 on one worker), `ship <log>`."""
import re,sys,statistics as st
mode,lines=sys.argv[1],open(sys.argv[2]).read().splitlines()
if mode=='kill':
    arms=[];cur=None
    for l in lines:
        if m:=re.match(r'KILL \d+ (\w)',l): cur=(m[1],{}); arms.append(cur)
        elif m:=re.match(r'Benchmark\w+/(\S+?)(?:-\d+)?\s.*?([\d.]+) GMAC/s',l): cur[1][m[2] and m[1]]=float(m[2])
    print('arms',''.join(a for a,_ in arms)); ok=len(arms)==8
    for c in arms[0][1]:
        A=[v[c] for a,v in arms if a=='A']; B=[v[c] for a,v in arms if a=='B']
        pairs=[(arms[i][1][c],arms[i+1][1][c]) if arms[i][0]=='A' else (arms[i+1][1][c],arms[i][1][c]) for i in range(0,len(arms)-1,2)]
        r=[b/a for a,b in pairs]; med=st.median(B)/st.median(A); gate=c.endswith('/M512/w1')
        print(f"{c:24} A {st.median(A):7.1f} B {st.median(B):7.1f} GMAC/s  {med:5.2f}x  pairs {min(r):.2f}-{max(r):.2f}" + (f"  KILL LINE 2.0: {'survives' if med>=2 else 'KILLED'}" if gate else ''))
        if gate and med<2: ok=False
    sys.exit(0 if ok else 1)
R=[];cur=None
for l in lines:
    if m:=re.match(r'ARM (\S+) pair=(\d+) (\w)',l): cur=dict(ph=m[1],p=int(m[2]),a=m[3]); R.append(cur)
    elif m:=re.search(r'depth=(\d+) rep=\d+: ttft ([\d.]+) ms',l): cur['ttft',int(m[1])]=float(m[2])
    elif m:=re.search(r'depth=(\d+) rep=\d+ SPLIT fwd ([\d.]+)',l): cur['dec',int(m[1])]=float(m[2])
    elif m:=re.search(r'(\d+)\s+(maximum resident set size|peak memory footprint)',l): cur[m[2][:4]]=int(m[1])/2**20
    elif 'FAIL' in l: print('FAIL',cur)
def cmp(ph,key,name):
    P={}
    for r in R:
        if r['ph']==ph and key in r: P.setdefault(r['p'],{})[r['a']]=r[key]
    P=[v for v in P.values() if len(v)==2]
    if not P: return
    r=[v['A']/v['B'] for v in P]; A=st.median(v['A'] for v in P); B=st.median(v['B'] for v in P)
    print(f"{ph:6} {name:18} n={len(P)} A {A:9.1f} B {B:9.1f}  A/B median {st.median(r):.3f} ({min(r):.3f}-{max(r):.3f})  B lower in {sum(x>1 for x in r)}/{len(r)}")
for ph,d in (('k512',512),('k512',128),('k3900',3900)):
    cmp(ph,('ttft',d),f'ttft@{d} ms'); cmp(ph,('dec',d),f'decode@{d} ms')
for ph in ('k512','k3900'): cmp(ph,'maxi','max RSS MiB'); cmp(ph,'peak','footprint MiB')
