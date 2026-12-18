"""Exploratory (RESULTS.md): the 73 Qwen3-ASR clips at --ctx 4096, where the encoder fits on an 8 GB card, with the decoder on the CPU
(the build before the change) and on CUDA. Usage, from the repo root: encoder_split.py [--embed-int4=false]. raw/head-int8.* is the run with the flag."""
import os, subprocess, sys
p='docs/measurements/is-p49-audio-resident-2026-12/p49.py'
src=open(p).read(); src=src[:src.index('if sys.argv[1:] == ["check"]')].replace('"--backend", backend]','"--backend", backend, "--ctx", "4096"] + sys.argv[1:]'); assert '"--ctx"' in src
g={'__file__':os.path.abspath(p),'__name__':'x'}; exec(src,g)
import json
m='qwen3-asr-0.6b'; O=os.path.expanduser('~/goinfer-work/is-p49-out'); B=os.path.expanduser('~/goinfer-work/is-p49-bin/')
IDS=g['IDS']; a=sum(map(g['seconds'],IDS)); cpu=g['recorded'](m,'cpu')[0]
rec={'encoder cpu, decoder cpu (IS-B6)':cpu,'encoder cpu, decoder cuda (G3)':json.load(open(O+'/wer.json'))[m]['cuda']}
for name,b in (('encoder cuda, decoder cpu (before the change)','serve-cuda-old'),('encoder cuda, decoder cuda (after)','serve-cuda-2')):
    log=f"{O}/ctx4096-{b}.log"
    with g['Server'](B+b,m,'cuda',log) as s:
        s.clip(IDS[-1]); r={i:s.clip(i) for i in IDS}
    rec[name]={i:v[0] for i,v in r.items()}; w=sum(v[1] for v in r.values())
    print(f"{name}: {w:.1f} s, RTF {a/w:.2f}; encoder on cuda: {'layers on cuda)' in open(log).read()}",flush=True)
for n,t in rec.items():
    e,k=g['errors'](t); per={i:g['dist'](g['norm'](g['refs'][i]),g['norm'](g['clean'](t[i]))) for i in IDS}; rec[n]={'texts':t,'errors':per}
    print(f"{n}: {e} errors of {k} = {100*e/k:.2f}%")
base=rec['encoder cpu, decoder cpu (IS-B6)']['errors']
for n in rec: print(n,'per-clip change from cpu/cpu:',{i:rec[n]['errors'][i]-base[i] for i in IDS if rec[n]['errors'][i]!=base[i]})
json.dump(rec,open(O+'/encoder-split.json','w'),indent=1,ensure_ascii=False)
