import json,collections,statistics as st
T=collections.defaultdict(dict)
for l in open('b/cells.jsonl'):
    r=json.loads(l)
    if not r['void']: T[(r['model'],r['depth'])][int(r['cap'])]=st.median(r['ttft'])
tot={c:sum(g[c] for g in T.values()) for c in (6,8,12,16,32)}; assert len(T)==6
best=min(tot.values()); print(min(c for c in tot if tot[c]<=1.03*best))
