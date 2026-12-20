#!/usr/bin/env python3
"""reuse-compare.py KV ARM...: each arm against served-KV, turn by turn: the first token that differs with each arm's margin there (the log-probability
by which its own choice beats the other arm's), and, over the tokens before it, the largest difference in log-probability of the served top five."""
import json,os,sys
V=os.path.dirname(os.path.abspath(__file__))+'/reuse/'; kv=sys.argv[1]; L=lambda a:{(o['conv'],o['turn']):o for o in json.load(open(V+a+'.json'))}
A=L('served-'+kv); R=L(sys.argv[2]) if len(sys.argv)>2 and sys.argv[2]=='-' else None
for b in sys.argv[2:]:
    B=L(b); print(f'== served-{kv} against {b}')
    for k in sorted(A):
        a,o=A[k]['lp'],B[k]['lp']; assert A[k]['prompt']==B[k]['prompt'],k
        n=next((i for i,(x,y) in enumerate(zip(a,o)) if x[0]!=y[0]),None); m=min(len(a),len(o)) if n is None else n+1
        d=max(abs(a[i][2][t]-o[i][2][t]) for i in range(m) for t in sorted(a[i][2],key=a[i][2].get)[-5:] if t in o[i][2])
        f=max(abs(a[0][2][t]-o[0][2][t]) for t in sorted(a[0][2],key=a[0][2].get)[-5:] if t in o[0][2])
        line=f'conversation {k[0]} turn {k[1]}, prompt {A[k]["prompt"]}, reused {A[k]["reused"]} against {B[k].get("reused")}: max |d logprob| first token {f:.4f}, to the split {d:.4f}; '
        if n is None: line+=f'same {m} tokens'
        else:
            x,y=a[n][0],o[n][0]; ga=a[n][2].get(x,9)-a[n][2].get(y,-99); gb=o[n][2].get(y,9)-o[n][2].get(x,-99)
            line+=f'split at token {n} (position {A[k]["prompt"]+n}): {x!r} by {ga:.3f} against {y!r} by {gb:.3f}; other arm: {B[k]["text"][:170]!r}'
        print('  ',line)
