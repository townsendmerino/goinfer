#!/usr/bin/env python3
"""reuse-replay.py ARM...: the two follow-up conversations of paths.py, with per-token log-probabilities. Untimed.
served-KV (KV f32|f16) replays them as served, both conversations in turn on one server, and fixes the messages every other arm of that KV sends.
cold-KV sends each turn alone to a fresh server. full-KV keeps every position of a conversation (--windowed-kv=false, one slot), with reuse;
fullcold-KV the same, cold. exact-KV and exactcold-KV are served and cold with --exact-prefill. cpu-KV is the CPU backend with f32 KV and its exact
prefill, cold: other kernels and other code. Each server runs under its own shared hold of the timing lock."""
import gzip,json,os,subprocess,sys,time,urllib.request
V=os.path.dirname(os.path.abspath(__file__)); H=os.path.expanduser('~'); M=H+'/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf'; U='http://127.0.0.1:18096'
RT=H+'/goinfer-bench/pt17-x86-2026-12-19/bin/repotool-362ed3afb'
P=[gzip.open(f'{V}/prompts/p0{i}.txt.gz','rt').read() for i in (5,6)]
ASK='And what is its second main point? One sentence.'
def first(i): return [{'role':'user','content':f'Document {i}. In one sentence, what is this about?\n\n'+P[i][:6700]}]
def post(msgs,n=40):
    b=json.dumps({'messages':msgs,'temperature':0,'max_tokens':n,'logprobs':True,'top_logprobs':20}).encode()
    r=json.load(urllib.request.urlopen(urllib.request.Request(U+'/v1/chat/completions',b,{'Content-Type':'application/json'}),timeout=1800)); c=r['choices'][0]
    return {'text':c['message']['content'],'prompt':r['usage']['prompt_tokens'],'n':r['usage']['completion_tokens'],'finish':c['finish_reason'],'lp':[(x['token'],x['logprob'],{y['token']:y['logprob'] for y in x['top_logprobs']}) for x in c['logprobs']['content']]}
class Server:
    def __init__(s,arm,tag,x):
        s.log=f'{V}/reuse/server-{arm}-{tag}.log'
        be=['--backend','cpu'] if arm.startswith('cpu') else ['--backend','cuda','--require-backend']
        s.p=subprocess.Popen([RT,'timing-lock','run','--shared','--label','pf11-reuse-replay','--',V+'/bin/serve-B','--model',M,*be,'--quant','q4k','--ctx','4096','--addr','127.0.0.1:18096','--log-requests',*x],stdout=open(s.log,'w'),stderr=subprocess.STDOUT,start_new_session=True)
        for _ in range(400):
            if s.p.poll() is not None: sys.exit(f'{arm}: server ended, see {s.log}')
            try: urllib.request.urlopen(U+'/v1/models',timeout=2).read(); return
            except OSError: time.sleep(.5)
        sys.exit('no server')
    def stop(s): os.killpg(s.p.pid,15); s.p.wait(90)
    def reused(s): return [l.split('reused=')[1].split()[0] for l in open(s.log) if 'reused=' in l and 'prompt_tokens' in l]
for arm in sys.argv[1:]:
    if subprocess.run(['gh','pr','view','1942','--repo','townsendmerino/goinfer','--json','state','-q','.state'],capture_output=True,text=True).stdout.strip()=='MERGED' and not os.environ.get('GO'): sys.exit(f'STOP before {arm}: session B has been triggered')
    kind,kv=arm.split('-'); out=[]; t0=time.time()
    x=['--kv','f32','--cpu-exact-prefill'] if kind=='cpu' else ['--kv',kv]
    if kind.startswith('full'): x+=['--windowed-kv=false','--kv-sessions','1']
    if kind.startswith('exact'): x+=['--exact-prefill']
    if kind=='served':
        s=Server(arm,'all',x); c=[first(0),first(1)]
        for turn in range(3):
            for i in (0,1): q=post(c[i]); out.append({'conv':i,'turn':turn,**q}); c[i]+=[{'role':'assistant','content':q['text']},{'role':'user','content':ASK}]
        s.stop(); ru=s.reused(); json.dump(c,open(f'{V}/reuse/messages-{kv}.json','w'))
    else:
        C=json.load(open(f'{V}/reuse/messages-{kv}.json')); ru=[]; cold='cold' in kind or kind=='cpu'
        turns=[(0,2),(1,2),(1,1),(0,1),(1,0),(0,0)] if kind=='cpu' else [(i,t) for i in (0,1) for t in range(3)] if kind!='exact' else [(i,t) for t in range(3) for i in (0,1)]
        s=None
        for i,t in turns:
            if s is None or (cold and kind!='cpu') or (kind=='full' and t==0):
                if s: s.stop(); ru+=s.reused()
                s=Server(arm,f'{i}{t}',x+(['--kv-sessions','0'] if kind=='cpu' else []))
            out.append({'conv':i,'turn':t,**post(C[i][:2*t+1])}); json.dump(out,open(f'{V}/reuse/{arm}.json','w')); print(arm,i,t,round(time.time()-t0),'s',flush=True)
        s.stop(); ru+=s.reused()
    for o,r in zip(out,ru): o['reused']=r
    json.dump(out,open(f'{V}/reuse/{arm}.json','w')); print(f'{arm} done in {time.time()-t0:.0f} s, reused',ru,flush=True)
