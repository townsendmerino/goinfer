import json, re, statistics as st
P={('0.5B',512):(.547,.721),('0.5B',3900):(5.0,5.7),('1.5B',512):(1.17,1.33),('1.5B',3900):(10.4,11.6),('phi3-mini',512):(2.8,3.8),('phi3-mini',3900):(24.5,33.4)}
for (m,d),(l,o) in P.items():
    t=json.load(open(f'window/{m}-{d}-trace.json')); p=json.load(open(f'window/{m}-{d}-plain.json')); a=json.load(open(f'window/{m}-{d}-trace.ops.json'))
    f=lambda j:st.median((b-x)/1e9 for x,b in j['wins']); T,Q=f(t),f(p); n=len(t['wins']); O=a['ops']; w=a['wall']
    B={k:v['bound']/n for k,v in O.items()}; at=sum(v for k,v in B.items() if k.startswith('attn')); tot=sum(B.values())
    ul=100*(1-sum(v['idle'] for k,v in O.items() if not k.startswith('other'))/sum(v['idle'] for v in O.values()))
    s1=sum(v for k,v in B.items() if k in('rope','norm','residual') or k.startswith('other'))
    print(f"{m:9s} {d:4d} plain {Q:7.3f} trace/plain {T/Q:.3f} scale {a['scale']:.3f} idle of 16 {100*a['unused']/16/w:3.0f}% unlisted idle {ul:.1f}% own swap {t['peak'][1]},{p['peak']}")
    print(f"     bounds s: attention {at:.2f} ({100*at*n/w:.0f}%) activation {B.get('activation',0):.2f} ({100*B['activation']*n/w:.0f}%) quantize {B.get('matmul: quantize the activations',0):.2f} ({100*B.get('matmul: quantize the activations',0)*n/w:.0f}%) rope+norm+residual+other {s1:.2f} ({100*s1*n/w:.0f}%) | all {tot:.2f}: ceiling {Q-tot:.2f} s vs llama.cpp {l} = {l/(Q-tot):.2f}x, Ollama {o} = {o/(Q-tot):.2f}x (now {l/Q:.2f}, {o/Q:.2f})")
    print("     named (>=10%):",[f"{k} {100*v*n/w:.0f}%" for k,v in B.items() if v*n/w>=.1], "| CPU-s per pass: matmul %.1f attn %.1f all %.1f"%(sum(v['cpu'] for k,v in O.items() if k.startswith('matmul'))/n,sum(v['cpu'] for k,v in O.items() if k.startswith('attn'))/n,a['cpu']/n))
