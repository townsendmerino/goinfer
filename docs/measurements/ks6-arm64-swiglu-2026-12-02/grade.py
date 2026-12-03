import re,sys,statistics as st,collections as C
runs=[];cur=None
for l in open(sys.argv[1]):
    m=re.match(r'ARM (\S+) round=(\d+) (\w)',l)
    if m: cur=dict(model=m[1],round=int(m[2]),arm=m[3],fwd=[],act=[]); runs.append(cur); continue
    m=re.search(r'rep=(\d+) SPLIT fwd ([\d.]+) .*?gate\+up ([\d.]+) act ([\d.]+)',l)
    if m and int(m[1])>0: cur['fwd'].append(float(m[2])); cur['act'].append(float(m[4])); cur.setdefault('mix',[]).append(float(m[3])+float(m[4]))   # first repeat dropped, as registered
for r in runs: r['x']=st.median(r['mix']); r['f'],r['a']=st.median(r['fwd']),st.median(r['act'])
for model in ('0.5B','1.5B'):
    R=[r for r in runs if r['model']==model]; by=C.defaultdict(list)
    for r in R: by[r['arm'],r['round']].append(r)
    arms=sorted({r['arm'] for r in R})
    print(f"== {model}: {len(R)} processes, reps kept {set(len(r['fwd']) for r in R)}")
    for a in arms:
        f=[r['f'] for r in R if r['arm']==a]; x=[r['a'] for r in R if r['arm']==a]
        print(f"  {a}: n={len(f)} fwd med {st.median(f):.2f} ({min(f):.2f}-{max(f):.2f})  act med {st.median(x):.3f} ({min(x):.3f}-{max(x):.3f})  gate+up+act med {st.median([r['x'] for r in R if r['arm']==a]):.3f}")
    for p,q in (('A','B'),('A','C'),('B','C')):
        if p in arms and q in arms:
            P=[(u,v) for rd in range(1,6) for u,v in zip(by[p,rd],by[q,rd])]
            rat=[u['f']/v['f'] for u,v in P]; da=[u['a']-v['a'] for u,v in P]; df=[u['f']-v['f'] for u,v in P]
            print(f"  {p} vs {q}: {q} faster in {sum(x>1 for x in rat)}/{len(rat)} pairs, fwd ratio med {st.median(rat):.3f} ({min(rat):.3f}-{max(rat):.3f}), fwd saved {st.median(df):.2f} ms, act saved {st.median(da):.2f} ms")
