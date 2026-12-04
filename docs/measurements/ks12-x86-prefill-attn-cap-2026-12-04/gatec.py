import json,collections,statistics as st
G=collections.defaultdict(list)
for l in open('c/cells.jsonl'): r=json.loads(l); G[(r['model'],r['depth'])].append(r)
print('cells',sum(map(len,G.values())),'void',[r['tag'] for g in G.values() for r in g if r['void']])
for k,g in G.items():
    A=[r for r in g if r['cap']=='6']; B=[r for r in g if r['cap']!='6']; m=lambda r:st.median(r['ttft']); p=[m(a)/m(b) for a,b in zip(A,B)]
    print(k,'cap 6 %.0f ms, cap %s %.0f ms'%(st.median(map(m,A)),B[0]['cap'],st.median(map(m,B))),'pairs',[round(x,3) for x in p],'median %.3f'%st.median(p),'| rss MiB %d -> %d'%(st.median(a['rss'] for a in A),st.median(b['rss'] for b in B)))
