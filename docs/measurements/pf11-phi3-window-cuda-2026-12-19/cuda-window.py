#!/usr/bin/env python3
"""cuda-window.py SERVE_A SERVE_B MODEL OUT_DIR STEPS: Phi-3-mini-4k on CUDA without its window (A, the commit before the merge) and with it (B).
Steps: banners (fit, KV plan, paths, refusals of --kv int8 and f16), replies (one question at about 864, 2,595, 3,244 and 3,900 prompt tokens),
served (A B C C B A, C is the window with --kv f16, a fresh server a cell: three 512- and three 3,900-token prompts, 64 new tokens), clients (A B B A: two clients at once), spec (A B B A: --spec ngram on a copy of code).
Run it under the exclusive timing lock. A served or clients cell waits for a 1-minute load of at most 2.0; one that starts above 8.0 is void."""
import atexit,glob,gzip,json,os,re,signal,statistics as st,subprocess,sys,threading,time,urllib.request,urllib.error
A,B,MODEL,OUT,STEPS=sys.argv[1:6]
URL='http://127.0.0.1:18096'; BIN={'A':A,'B':B,'C':B}; XTRA={'C':['--kv','f16']}; HERE=os.path.dirname(os.path.abspath(__file__))
FLAGS=['--backend','cuda','--quant','q4k','--ctx','4096','--addr','127.0.0.1:18096','--require-backend']
DOCS=[gzip.open(p,'rt').read() for p in sorted(glob.glob(HERE+'/prompts/*.txt.gz'))]
P05=gzip.open(HERE+'/prompts/p05.txt.gz','rt').read()
T0=time.time(); res={}
def say(*a): print(time.strftime('%H:%M:%S'),f'[{time.time()-T0:5.0f}s]',*a,flush=True)
def save(k,v): res[k]=v; json.dump(v,open(f'{OUT}/{k}.json','w'),indent=1)
class Server:
    def __init__(s,arm,name,extra=(),need=True):
        s.log=f'{OUT}/server-{name}-{arm}.log'; s.vram=s.hwm=s.swap=0; s.up=False
        s.p=subprocess.Popen([BIN[arm],'--model',MODEL,*FLAGS,*XTRA.get(arm,[]),*extra],stdout=open(s.log,'w'),stderr=subprocess.STDOUT)
        atexit.register(lambda:s.p.poll() is None and s.p.terminate())
        for _ in range(360):
            if s.p.poll() is not None: break
            try: urllib.request.urlopen(URL+'/v1/models',timeout=2).read(); s.up=True; break
            except OSError: time.sleep(.5)
        if need and not s.up: sys.exit('server did not serve, see '+s.log)
        if s.up: s.run=True; s.t=threading.Thread(target=s.watch,daemon=True); s.t.start()
    def watch(s):
        while s.run:
            o=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout
            for l in o.splitlines():
                a=[x.strip() for x in l.split(',')]
                if a[0]==str(s.p.pid) and a[1].isdigit(): s.vram=max(s.vram,int(a[1]))
            try: t=open(f'/proc/{s.p.pid}/status').read(); s.hwm=int(re.search(r'VmHWM:\s+(\d+)',t)[1])//1024; s.swap=max(s.swap,int(re.search(r'VmSwap:\s+(\d+)',t)[1]))
            except OSError: pass
            time.sleep(1)
    def stop(s):
        if s.up: time.sleep(1.2); s.run=False; s.t.join()
        if s.p.poll() is None: s.p.send_signal(signal.SIGTERM)
        s.p.wait(60)
        return {'vram_mib':s.vram,'vmhwm_mib':s.hwm,'vmswap_kb':s.swap}
def ask(text,n=64,temp=0):
    b={'messages':[{'role':'user','content':text}],'temperature':temp,'max_tokens':n,'seed':1,'stream':True,'stream_options':{'include_usage':True}}
    t=time.perf_counter(); first=last=None; u={}; out=''
    with urllib.request.urlopen(urllib.request.Request(URL+'/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=300) as r:
        for l in r:
            if not l.startswith(b'data: ') or b'[DONE]' in l: continue
            m=json.loads(l[6:]); u=m.get('usage') or u
            for c in m.get('choices') or []:
                x=(c.get('delta') or {}).get('content')
                if x: last=time.perf_counter(); first=first or last; out+=x
    k=u['completion_tokens']
    return {'prompt':u['prompt_tokens'],'cached':(u.get('prompt_tokens_details') or {}).get('cached_tokens',0),'n':k,'ttft_s':first-t if first else None,'decode':(k-1)/(last-first) if first and last>first else None,'text':out}
def quiet():
    for _ in range(30):
        if os.getloadavg()[0]<=2: break
        time.sleep(20)
    l=os.getloadavg()[0]; m=int(re.search(r'MemAvailable:\s+(\d+)',open('/proc/meminfo').read())[1])//1024
    if l>8 or m<8000: sys.exit(f'VOID start: load1 {l} MemAvailable {m} MiB')
    return {'load1':l,'available_mib':m}
def doc(i,chars): return f'Document {i}. Summarize what follows.\n\n'+DOCS[i][:chars]
def banner(log): return [l.rstrip() for l in open(log) if re.search(r'fit:|KV plan|kv|path|window|declin|fall|refus|slot|batch|spec',l,re.I)]
if 'banners' in STEPS:
    r={}
    for arm,name,x in (('A','auto',[]),('B','auto',[]),('A','int8',['--kv','i8']),('B','int8',['--kv','i8']),('C','f16',[])):
        s=Server(arm,'banner-'+name,x,need=False)
        t=ask('Write one sentence about rivers. '*40,16)['text'] if s.up else None
        m=s.stop(); r[arm+'-'+name]={'served':s.up,'reply':t,**m,'lines':banner(s.log)}
        say(arm,name,'served' if s.up else 'REFUSED',m); [print('     ',l) for l in r[arm+'-'+name]['lines']]
    save('banners',r)
if 'replies' in STEPS:
    r=[]
    for arm in 'AB':
        s=Server(arm,'replies')
        for chars in (2400,7000,9000,10850):
            try: q=ask(f'Text {chars}:\n'+P05[:chars]+'\n\nIn one plain English sentence, what is the text above about?',48)
            except urllib.error.HTTPError as e: say(arm,chars,e.code,e.read()[:200]); continue
            r.append({'arm':arm,'chars':chars,**q}); say(arm,q['prompt'],repr(q['text'][:230]))
        s.stop()
    save('replies',r)
if 'served' in STEPS:
    s=Server('A','calibrate'); plan=[]
    for size in (512,3900):
        for _ in range(3):
            i=len(plan); chars=int(size*2.2)
            for _ in range(8):
                n=ask(doc(i,chars),1)['prompt']
                if abs(n-size)<=size*.01: break
                chars=int(chars*size/n)
            else: sys.exit(f'document {i} did not calibrate')
            plan.append((size,i,chars)); say('calibrated document',i,size,'->',n)
    s.stop(); cells=[]
    for k,arm in enumerate('ABCCBA'):
        c={'arm':arm,**quiet()}; s=Server(arm,f'served{k}'); ask('Write one sentence about rivers. '*40); c['runs']=[]
        for size,i,chars in plan:
            q={'size':size,'doc':i,**ask(doc(i,chars))}; c['runs'].append(q); say(arm,size,f"doc {i} prompt {q['prompt']} cached {q['cached']} ttft {q['ttft_s']:.3f} s decode {q['decode'] or 0:.1f} tok/s, {q['n']} tokens")
        c.update(s.stop()); say(f"cell {k} arm {arm} load1 {c['load1']:.2f} peak device {c['vram_mib']} MiB host {c['vmhwm_mib']} MiB swap {c['vmswap_kb']} kB"); cells.append(c); save('served',cells)
    for size in (512,3900):
        for key in ('ttft_s','decode'):
            v={a:[q[key] for c in cells if c['arm']==a for q in c['runs'] if q['size']==size] for a in 'ABC'}
            for a in 'BC':
                pr=[y/x for x,y in zip(v['A'],v[a])]; say(f"{size} {key}: A {st.median(v['A']):.3f} {a} {st.median(v[a]):.3f} {a}/A {st.median(v[a])/st.median(v['A']):.3f} pairs {' '.join(f'{x:.3f}' for x in pr)}")
if 'clients' in STEPS:
    cells=[]
    for k,arm in enumerate('ABBA'):
        c={'arm':arm,**quiet(),'pairs':[],'alone':[]}; s=Server(arm,f'clients{k}'); ask(doc(19%len(DOCS),1150),16)
        for size,chars in (('500',1150),('2600',6900)):
            for r in range(3):
                two=[None,None]; t=time.perf_counter()
                th=[threading.Thread(target=lambda j=j:two.__setitem__(j,ask(f'Round {size} {r} {j}. Explain in detail what follows.\n\n'+DOCS[2*r+j][:chars],128))) for j in (0,1)]
                [x.start() for x in th]; [x.join() for x in th]; w=time.perf_counter()-t; n=sum(x['n'] for x in two)
                c['pairs'].append({'size':size,'wall':w,'tok_s':n/w,'later_ttft':max(x['ttft_s'] for x in two),'res':two}); say(arm,size,f"two clients: {n} tokens in {w:.2f} s, {n/w:.1f} tok/s, first tokens {two[0]['ttft_s']:.2f} and {two[1]['ttft_s']:.2f} s")
        c.update(s.stop()); say(f"cell {k} arm {arm} load1 {c['load1']:.2f} peak device {c['vram_mib']} MiB host {c['vmhwm_mib']} MiB"); cells.append(c); save('clients',cells)
    for size in ('500','2600'):
        for key in ('tok_s','later_ttft'):
            v={a:[q[key] for c in cells if c['arm']==a for q in c['pairs'] if q['size']==size] for a in 'AB'}; pr=[y/x for x,y in zip(v['A'],v['B'])]
            say(f"two clients {size} {key}: A {st.median(v['A']):.3f} B {st.median(v['B']):.3f} B/A {st.median(v['B'])/st.median(v['A']):.3f} pairs {' '.join(f'{x:.3f}' for x in pr)}")
if 'spec' in STEPS:
    cells=[]
    for k,arm in enumerate('ABBA'):
        c={'arm':arm,**quiet(),'runs':[]}; s=Server(arm,f'spec{k}',['--spec','ngram','--log-requests']); ask('Write one sentence about rivers. '*40)
        for r in range(3):
            code='\n'.join(f'func clamp{r}{i}(v, lo, hi int) int {{\n\tif v < lo {{\n\t\treturn lo\n\t}}\n\tif v > hi {{\n\t\treturn hi\n\t}}\n\treturn v\n}}\n' for i in range(4))
            q=ask(f'Copy this Go code exactly, with no comments:\n\n{code}',400); c['runs'].append(q); say(arm,f"copy {r}: prompt {q['prompt']}, {q['n']} tokens, first {q['ttft_s']:.3f} s, decode {q['decode']:.1f} tok/s")
        c.update(s.stop()); c['requests']=re.findall(r'completion_tokens=.*',open(s.log).read()); say('  ',[x.split('spec=')[1] if 'spec=' in x else 'no speculation' for x in c['requests']]); cells.append(c); save('spec',cells)
    v={a:[q['decode'] for c in cells if c['arm']==a for q in c['runs']] for a in 'AB'}; say(f"copy with --spec ngram, decode tok/s: A {st.median(v['A']):.1f} B {st.median(v['B']):.1f} B/A {st.median(v['B'])/st.median(v['A']):.3f} pairs {' '.join(f'{y/x:.3f}' for x,y in zip(v['A'],v['B']))}; same text {sum(x['text']==y['text'] for x,y in zip(*[[q for c in cells if c['arm']==a for q in c['runs']] for a in 'AB']))} of 6")
say('DONE')
