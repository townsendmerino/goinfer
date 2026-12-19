# paths.py: untimed. Each arm (and the window arm with f16 KV): n-gram speculation on a code copy, two conversations with follow-ups, two clients.
import subprocess,time,urllib.request,os,re,json,gzip,threading
V=os.path.dirname(os.path.abspath(__file__)); M=os.path.expanduser('~/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf'); U='http://127.0.0.1:18096'
P=[gzip.open(f'{V}/prompts/p0{i}.txt.gz','rt').read() for i in (5,6)]
def post(msgs,n=64):
    b=json.dumps({'messages':msgs,'temperature':0,'max_tokens':n}).encode()
    r=json.load(urllib.request.urlopen(urllib.request.Request(U+'/v1/chat/completions',b,{'Content-Type':'application/json'}),timeout=300)); u=r['usage']
    return r['choices'][0]['message']['content'],u['prompt_tokens'],(u.get('prompt_tokens_details') or {}).get('cached_tokens',0),u['completion_tokens']
def run(arm,name,x,f):
    log=f'{V}/out/server-{name}-{arm}.log'
    p=subprocess.Popen([f'{V}/bin/serve-{arm}','--model',M,'--backend','cuda','--quant','q4k','--ctx','4096','--addr','127.0.0.1:18096','--require-backend','--log-requests',*x],stdout=open(log,'w'),stderr=subprocess.STDOUT)
    try:
        for _ in range(240):
            if p.poll() is not None: print(arm,name,'did not serve'); print(open(log).read()[-600:]); return
            try: urllib.request.urlopen(U+'/v1/models',timeout=2).read(); break
            except OSError: time.sleep(.5)
        print('==',arm,name,*x,flush=True); f()
    finally: p.terminate(); p.wait(60)
    for l in open(log):
        if re.search(r'specul|spec=|declin|fall|reused=|snapshot|request_id|route',l): print('   ',l.rstrip()[:330],flush=True)
code='func clamp(v, lo, hi int) int {\n\tif v < lo {\n\t\treturn lo\n\t}\n\tif v > hi {\n\t\treturn hi\n\t}\n\treturn v\n}\n\nfunc sum(xs []int) int {\n\tt := 0\n\tfor _, x := range xs {\n\t\tt += x\n\t}\n\treturn t\n}\n'
def spec(): print('   reply',post([{'role':'user','content':'Copy this Go code exactly, with no comments:\n\n'+code}],220)[1:],flush=True)
def talk():
    c=[[{'role':'user','content':f'Document {i}. In one sentence, what is this about?\n\n'+P[i][:n]}] for i,n in ((0,6700),(1,6700))]
    for turn in range(3):
        for i in (0,1):
            t,p,k,n=post(c[i],40); print(f'   conversation {i} turn {turn}: prompt {p}, {k} reused; {t[:90]!r}',flush=True)
            c[i]+=[{'role':'assistant','content':t},{'role':'user','content':'And what is its second main point? One sentence.'}]
for arm,kv in (('A',[]),('B',[]),('B',['--kv','f16'])):
    s='f16' if kv else 'auto'
    run(arm,'spec'+s,['--spec','ngram',*kv],spec); run(arm,'talk'+s,kv,talk)
