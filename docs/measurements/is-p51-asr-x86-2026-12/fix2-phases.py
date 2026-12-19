import json,glob,os
def L(*p): return sum(p)
for m,P in(("whisper-small",32),("whisper-small",12),("whisper-large-v3-turbo",32)):
    cells=sorted(glob.glob(f"cap/{m}-{P}-*.jsonl"),key=lambda f:int(f.split(f"{m}-{P}-")[1].split("-")[0])); R={}
    for f in cells:
        rs=[r for r in map(json.loads,open(f)) if not r["warm"]]; p={}
        for r in rs:
            for k,v in r["phases"].items(): p[k]=p.get(k,0)+v
        R.setdefault(f.rsplit("-",1)[1][:-6],[]).append((sum(r["total"] for r in rs),p))
    print(m,"P",P)
    for a,v in R.items():
        mean=lambda k: sum(p.get(k,0) for _,p in v)/len(v)
        print(f"  {a:7} total",*(f"{t:6.0f}" for t,_ in v),f"| mean {sum(t for t,_ in v)/len(v):6.0f} | light {mean('enc.norm')+mean('sub.bias')+mean('enc.attn.copy')+mean('sub.residual'):5.0f} | proj matmul {mean('sub.matmul'):5.0f} attn {mean('enc.attn.matmul'):5.0f} softmax {mean('enc.attn.softmax'):5.0f} step {mean('d.step'):5.0f} crosskv {mean('d.crosskv'):4.0f}")
