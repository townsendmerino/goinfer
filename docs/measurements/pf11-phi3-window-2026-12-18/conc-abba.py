#!/usr/bin/env python3
"""conc-abba.py SERVE_A SERVE_B MODEL HOSTMEM OUT_JSON: two clients at once, then one sampled client, A B B A, a fresh server a cell.
A cell: three rounds of two simultaneous greedy requests of about 500 prompt tokens and 128 new ones (wall time, aggregate tokens a
second), then three requests alone at temperature 0.7 (decode rate). Voids like served-abba.py: load1 above 4.0, or too little memory."""
import atexit,glob,gzip,json,os,re,statistics as st,subprocess,sys,threading,time,urllib.request
A,B,MODEL,HOSTMEM,OUT=sys.argv[1:6]
URL='http://127.0.0.1:18096'
FLAGS=['--backend','metal','--quant','q4k','--ctx','4096','--addr','127.0.0.1:18096']
NEED=int(5.64*2**30+2e9)
D=os.path.expanduser('~/goinfer-work/pf11/docs/measurements/pf10-steel-vs-fused-gate-2026-12-18/prompts/')
DOCS=[gzip.open(p,'rt').read()[:1150] for p in sorted(glob.glob(D+'*.gz'))]
T0=time.time()
def say(*a): print(time.strftime('%H:%M:%S'),f'[{time.time()-T0:5.0f}s]',*a,flush=True)
def start(b,log):
    p=subprocess.Popen([b,'--model',MODEL,*FLAGS],stdout=open(log,'w'),stderr=subprocess.STDOUT)
    atexit.register(lambda:p.poll() is None and p.terminate())
    for _ in range(240):
        if p.poll() is not None: sys.exit('server exited, see '+log)
        try: urllib.request.urlopen(URL+'/v1/models',timeout=2).read(); return p
        except OSError: time.sleep(.5)
    sys.exit('no server')
def ask(i,temp,n=128):
    b={'messages':[{'role':'user','content':f'Document {i}. Explain in detail what follows.\n\n'+DOCS[i]}],'temperature':temp,'max_tokens':n,'stream':True,'stream_options':{'include_usage':True}}
    if temp: b['seed']=7
    t=time.perf_counter(); first=last=None; u={}; txt=''
    with urllib.request.urlopen(urllib.request.Request(URL+'/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=300) as r:
        for l in r:
            if not l.startswith(b'data: ') or b'[DONE]' in l: continue
            m=json.loads(l[6:]); u=m.get('usage') or u
            for c in m.get('choices') or []:
                x=(c.get('delta') or {}).get('content')
                if x: last=time.perf_counter(); first=first or last; txt+=x
    k=u['completion_tokens']
    return {'prompt':u['prompt_tokens'],'n':k,'ttft':first-t,'end':last-t,'decode':(k-1)/(last-first),'text':txt}
cells=[]
for n,arm in enumerate('ABBA'):
    for att in range(6):
        free=int(subprocess.run([HOSTMEM,'-reclaimable'],capture_output=True,text=True,check=True).stdout.split()[0]); l=os.getloadavg()[0]
        if l<=4 and free>=NEED: break
        say(f'VOID start arm {arm} load1 {l:.2f} reclaimable {free/2**30:.2f} GiB; waiting 60 s'); time.sleep(60)
    else: sys.exit('six void starts in a row')
    say(f'cell {n} arm {arm} load1 {l:.2f} reclaimable {free/2**30:.2f} GiB')
    p=start({'A':A,'B':B}[arm],f'{os.path.dirname(os.path.abspath(OUT))}/conc-{n}-{arm}.log')
    ask(19,0,16)
    c={'arm':arm,'load1':l,'pairs':[],'solo':[]}
    for r in range(3):
        res=[None,None]; t=time.perf_counter()
        th=[threading.Thread(target=lambda j=j:res.__setitem__(j,ask(2*r+j,0))) for j in (0,1)]
        [x.start() for x in th]; [x.join() for x in th]
        w=time.perf_counter()-t; tot=sum(x['n'] for x in res)
        c['pairs'].append({'wall':w,'tok_s':tot/w,'ttft':[x['ttft'] for x in res],'res':res}); say(f'  two clients: {tot} tokens in {w:.2f} s, {tot/w:.1f} tok/s, first tokens {res[0]["ttft"]:.2f} and {res[1]["ttft"]:.2f} s')
    for r in range(3):
        x=ask(8+r,0.7); c['solo'].append(x); say(f'  sampled alone: {x["n"]} tokens, decode {x["decode"]:.1f} tok/s')
    p.terminate(); p.wait(60); cells.append(c); json.dump(cells,open(OUT,'w'),indent=1)
g=lambda a,f:[y for c in cells if c['arm']==a for y in f(c)]
for name,f in (('two clients tok/s',lambda c:[x['tok_s'] for x in c['pairs']]),('second client first token s',lambda c:[max(x['ttft']) for x in c['pairs']]),('sampled decode tok/s',lambda c:[x['decode'] for x in c['solo']])):
    a,b=g('A',f),g('B',f); print(f'{name:28s} A {st.median(a):7.2f} B {st.median(b):7.2f} B/A {st.median(b)/st.median(a):.3f} | B higher in {sum(y>x for x,y in zip(a,b))}/{len(a)}')
