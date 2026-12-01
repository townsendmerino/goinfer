import re,sys,statistics as st,collections as C
L=open(sys.argv[1]).read().splitlines()
ttft=C.defaultdict(list);dw=C.defaultdict(list);ops=C.defaultdict(list);tot=C.defaultdict(list);spl=C.defaultdict(list)
for l in L:
    m=re.search(r'KS0 +[\d.]+s (\S+) \S+ depth=(\d+) rep=(\d+): ttft ([\d.]+) ms, decode wall ([\d.]+)',l)
    if m: k=(m[1],int(m[2]));ttft[k].append(float(m[4]));dw[k].append(float(m[5]));continue
    m=re.search(r'KS0 +[\d.]+s (\S+) depth=(\d+) rep=\d+ (prefill|decode) op=(\S+) +calls +\d+ +([\d.]+) ms/tok +([\d.]+) MB/tok +([\d.]+) GB/s',l)
    if m: ops[(m[1],int(m[2]),m[3],m[4])].append((float(m[5]),float(m[6]),float(m[7])));continue
    m=re.search(r'KS0 +[\d.]+s (\S+) depth=(\d+) rep=\d+ (prefill|decode): tokens (\d+), counted ([\d.]+) ms/tok, read ([\d.]+) MB/tok',l)
    if m: tot[(m[1],int(m[2]),m[3])].append((float(m[5]),float(m[6])));continue
    m=re.search(r'KS0 +[\d.]+s (\S+) depth=(\d+) rep=\d+ SPLIT fwd ([\d.]+) \| qkv ([\d.]+) core ([\d.]+) o ([\d.]+) \| gate\+up ([\d.]+) act ([\d.]+) down ([\d.]+) \| head ([\d.]+)',l)
    if m: spl[(m[1],int(m[2]))].append([float(x) for x in m.groups()[2:]])
def med(v): return st.median(v)
for k in sorted(ttft):
    print(f"\n== {k[0]} depth {k[1]}: ttft med {med(ttft[k]):.1f} ms (reps {ttft[k]}), decode wall med {med(dw[k]):.2f} ms/tok {dw[k]} spread {max(dw[k])/min(dw[k]):.3f}")
    for ph in ('prefill','decode'):
        t=tot.get((k[0],k[1],ph))
        if t: print(f"  {ph}: counted {med([x[0] for x in t]):.3f} ms/tok, {med([x[1] for x in t]):.1f} MB/tok")
        rows=[(o,v) for (m_,d,p,o),v in ops.items() if (m_,d,p)==(k[0],k[1],ph)]
        rows.sort(key=lambda r:-med([x[0] for x in r[1]]))
        for o,v in rows[:7]:
            print(f"    {o:11s} {med([x[0] for x in v]):8.3f} ms/tok {med([x[1] for x in v]):8.2f} MB/tok {med([x[2] for x in v]):6.1f} GB/s")
    s=spl.get(k)
    if s:
        cols=list(zip(*s)); n=['fwd','qkv','core','o','gate+up','act','down','head']
        print("  SPLIT med: "+" | ".join(f"{a} {med(c):.2f}" for a,c in zip(n,cols)))
