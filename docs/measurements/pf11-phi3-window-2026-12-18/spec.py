# spec.py A B: --spec ngram on a copy-heavy greedy reply (short prompt) without the window (A) and with it (B), order A B B A.
import subprocess,sys,time,os,json,urllib.request
W=os.path.expanduser('~/goinfer-work/pf11/'); U='http://127.0.0.1:18096'
code=''.join(f'func get{n}(m map[string]int) int {{\n\tv, ok := m["{n}"]\n\tif !ok {{\n\t\treturn 0\n\t}}\n\treturn v\n}}\n\n' for n in ('Alpha','Beta','Gamma','Delta','Omega','Sigma'))
msg=[{'role':'user','content':'Repeat this Go code exactly, changing nothing:\n```go\n'+code+'```'}]
for a in (0,1,1,0):
    log=W+f'spec-{"AB"[a]}.log'
    p=subprocess.Popen([sys.argv[1+a],'--model',os.path.expanduser('~/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf'),'--backend','metal','--quant','q4k','--ctx','4096','--spec','ngram','--log-requests','--addr','127.0.0.1:18096'],stdout=open(log,'w'),stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            if p.poll() is not None: raise SystemExit(open(log).read()[-600:])
            try: urllib.request.urlopen(U+'/v1/models',timeout=2).read(); break
            except OSError: time.sleep(.5)
        out=[]
        for _ in range(3):
            t=time.time(); r=json.load(urllib.request.urlopen(urllib.request.Request(U+'/v1/chat/completions',json.dumps({'messages':msg,'temperature':0,'max_tokens':300}).encode(),{'Content-Type':'application/json'}),timeout=300))
            out.append((r['usage']['completion_tokens'],round(time.time()-t,2)))
        print('AB'[a],'prompt',r['usage']['prompt_tokens'],'tokens, seconds:',out,flush=True)
    finally: p.terminate(); p.wait()
    print(''.join('   '+l[:260]+'\n' for l in open(log).read().splitlines() if 'spec' in l.lower() and 'concurrency' not in l))
