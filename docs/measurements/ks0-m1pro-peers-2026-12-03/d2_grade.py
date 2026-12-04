"""Grades KS0M d2 by its registered rule (KS task doc, 2026-12-03)."""
import json,sys,glob,os
from statistics import median,mean
D=sys.argv[1]
def spread(v): return (max(v)-min(v))/mean(v)*100
def label(p,a,b):
    if min(p)<0.97<=max(p): l='ambiguous'
    elif max(p)<0.97: l='behind'
    elif min(p)>1.03: l='ahead'
    else: l='level'
    if l in('ahead','behind') and max(spread(a),spread(b))>5: l=f'ambiguous (spread; every pair {l})'
    return l
for dep in (128,3900):
    for m in ('0.5B','1.5B','phi3-mini'):
        f=f'{D}/decode-{dep}-{m}.json'
        if not os.path.exists(f): print('MISSING',f); continue
        r={}
        for c in json.load(open(f)):
            if not c.get('engine'): continue
            if c.get('error') or not c.get('quant_matched') or c.get('void_starts') or c['counts']['token_gate']['verdict']!='ok' or c['counts']['swap'].get('swap_void'):
                print('  NOTE',m,dep,c['engine'],c['block'],c.get('error'),'void_starts',c.get('void_starts'),c['counts'].get('token_gate'))
            r.setdefault(c['engine'],[]).append((c['block'],c['runs']))
        v={e:[x for _,b in sorted(bs) for x in b] for e,bs in r.items()}
        for e in v: print(f'{m}@{dep} {e:9} med {median(v[e]):6.1f} spread {spread(v[e]):4.1f}%',[round(x,1) for x in v[e]])
        for p in ('llamacpp','ollama'):
            q=[a/b for a,b in zip(v['goinfer'],v[p])]
            print(f'   vs {p}: ratio of medians {median(v["goinfer"])/median(v[p]):.3f} median pair {median(q):.3f} [{min(q):.3f},{max(q):.3f}] n={len(q)} -> {label(q,v["goinfer"],v[p])}')
for m in ('0.5B','1.5B'):
    for c in json.load(open(f'{D}/prefill-{m}.json'))['cells']:
        a,b=c['goinfer']['ttft_ms_all'],c['ollama']['ttft_ms_all']; q=[y/x for x,y in zip(a,b)]
        print(f'prefill {m} K={c["depth"]} goinfer {median(a):.0f} ms ({c["goinfer"]["ttft_tok_s"]} tok/s, spread {spread(a):.1f}%) ollama {median(b):.0f} ms ({c["ollama"]["ttft_tok_s"]}, {spread(b):.1f}%) r {median(b)/median(a):.3f} [{min(q):.3f},{max(q):.3f}] -> {label(q,a,b)}')
        print('   ',[round(x) for x in a],[round(x) for x in b])
