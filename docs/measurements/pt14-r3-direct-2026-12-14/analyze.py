import re, sys, statistics as st
for f in sys.argv[1:]:
    U, C, F, voids = [], [], [], []
    for line in open(f):
        if not line.startswith('[round]'): continue
        kv = dict(re.findall(r'(\w+)=([\w.]+)', line))
        if 'VOID' in line: voids.append(line.strip()); continue
        d = {k: (float(v) if re.fullmatch(r'[\d.]+', v) else v) for k, v in kv.items()}
        {'U': U, 'C': C, 'F': F}[d['kind']].append(d)
    print(f'== {f}: U={len(U)} C={len(C)} F={len(F)} voids={len(voids)}')
    for v in voids: print('  ', v)
    med = lambda xs: st.median(xs)
    rng = lambda xs: (min(xs), max(xs))
    uw = [u['wall'] for u in U]
    print(f'  U wall median {med(uw):.3f} range {rng(uw)}')
    for k in ['wall','gemv','attn','rec','glue','moe','catSum']:
        xs=[c[k] for c in C]; print(f'  C {k:6s} median {med(xs):.3f} range {min(xs):.3f}-{max(xs):.3f}  share-of-Usum {100*med(xs)/med(uw):.1f}%')
    print(f'  validity: median C catSum / median U wall = {med([c["catSum"] for c in C])/med(uw):.4f}')
    D=[c['attn']-c['moe'] for c in C]; S=max(D)-min(D)
    print('  D per round', [round(x,3) for x in D], f'median {med(D):.3f} S {S:.3f}')
    others_attn = all(c['attn']>max(c['gemv'],c['rec'],c['glue']) for c in C)
    others_moe = all(c['moe']>max(c['gemv'],c['rec'],c['glue']) for c in C)
    if med(D)>S and min(D)>0 and others_attn: v='MET (attention largest)'
    elif med(D)<-S and max(D)<0 and others_moe: v='NOT MET (MoE FFN largest)'
    else: v='AMBIGUOUS'
    print('  verdict:', v)
    for k in ['wall','gemv','attn','rec','glue','moe','catSum','route','admit','expert','fold','shared']:
        xs=[x[k] for x in F]; print(f'  F {k:6s} median {med(xs):.3f} range {min(xs):.3f}-{max(xs):.3f}')
    print(f'  F moe - C moe (median): {med([x["moe"] for x in F])-med([c["moe"] for c in C]):.3f}')
