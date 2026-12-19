# reuse.py SERVER LOG: windowed prefix reuse, a third conversation (slot eviction, snapshot restore), and the same turns cold.
import sys,os,gzip,subprocess,time,json,urllib.request
D=os.path.expanduser('~/goinfer-work/pf11/docs/measurements/pf10-steel-vs-fused-gate-2026-12-18/prompts/')
docs=[gzip.open(D+f'p{i:02d}.txt.gz','rt').read() for i in (5,6,7)]
U='http://127.0.0.1:18096'
def start(log,*x):
    p=subprocess.Popen([sys.argv[1],'--model',os.path.expanduser('~/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf'),'--backend','metal','--quant','q4k','--ctx','4096','--addr','127.0.0.1:18096',*x],stdout=open(log,'w'),stderr=subprocess.STDOUT)
    for _ in range(240):
        try: urllib.request.urlopen(U+'/v1/models',timeout=2).read(); return p
        except OSError: time.sleep(.5)
    raise SystemExit('no server')
def ask(msgs):
    t=time.time(); r=json.load(urllib.request.urlopen(urllib.request.Request(U+'/v1/chat/completions',json.dumps({'messages':msgs,'temperature':0,'max_tokens':48}).encode(),{'Content-Type':'application/json'}),timeout=300))
    u=r['usage']; return r['choices'][0]['message']['content'],u['prompt_tokens'],(u.get('prompt_tokens_details') or {}).get('cached_tokens',0),time.time()-t
def first(d,n=6600): return [{'role':'user','content':'Text:\n'+d[:n]+'\n\nIn one plain English sentence, what is the text above about?'}]
Q={'role':'user','content':'Name one specific detail from the text.'}
p=start(sys.argv[2])
turns=[]
try:
    conv=[first(d) for d in docs]
    for i in (0,1,2,0,1,2):
        a,n,c,s=ask(conv[i]); turns.append((i,json.loads(json.dumps(conv[i])),a)); conv[i]+=[{'role':'assistant','content':a},Q]
        print('warm',i,'prompt',n,'cached',c,f'{s:.1f}s',repr(a[:150]),flush=True)
finally: p.terminate(); p.wait()
same=0
for i,m,a in turns[3:]:
    p=start(sys.argv[2]+'.cold')
    try: b,n,c,s=ask(m)
    finally: p.terminate(); p.wait()
    same+=a==b; print('cold',i,'prompt',n,'cached',c,f'{s:.1f}s','same text' if a==b else 'differs',repr(b[:150]),flush=True)
print('second turns with the same text warm and cold:',same,'of 3')
