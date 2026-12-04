import json,sys,collections,statistics as st
R=[json.loads(l) for l in open(sys.argv[1]+'/cells.jsonl')]; v=[r['tag'] for r in R if r['void']]; print('cells',len(R),'void',v)
if sys.argv[1]=='a':
    G=collections.defaultdict(list)
    for r in R: G[(r['model'],r['depth'])].append(r)
    for k,g in G.items():
        A=[r for r in g if r['bin']=='A.test']; B=[r for r in g if r['bin']=='B.test']; m=lambda r:st.median(r['ttft']); p=[m(a)/m(b) for a,b in zip(A,B)]; d=[a['dec'][0]/b['dec'][0] for a,b in zip(A,B) if b['dec'][0]]
        print(k,'ttft A %.0f B %.0f pairs'%(st.median(map(m,A)),st.median(map(m,B))),[round(x,3) for x in p],'median %.3f'%st.median(p),'| decode pairs',[round(x,3) for x in d],'A %.1f B %.1f ms/tok'%(st.median(a['dec'][0] for a in A),st.median(b['dec'][0] for b in B)),'| rss A %d B %d'%(st.median(a['rss'] for a in A),st.median(b['rss'] for b in B)))
else:
    T=collections.defaultdict(dict)
    for r in R: T[(r['model'],r['depth'])][int(r['cap'])]=(st.median(r['ttft']),r['rss'])
    for k,g in T.items(): print(k,{c:'%.0f ms %.2fx %d MiB'%(t,g[6][0]/t,m) for c,(t,m) in sorted(g.items())})
    print('total s',{c:round(sum(g[c][0] for g in T.values())/1e3,1) for c in (6,8,12,16,32)}); print('geomean speedup',{c:round(st.geometric_mean([g[6][0]/g[c][0] for g in T.values()]),3) for c in (6,8,12,16,32)})
