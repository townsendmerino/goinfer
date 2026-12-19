# doc5.py: the ~3,890-token prompt whose windowed reply had a garbled word, on goinfer (default, exact prefill) and on the windowed llama.cpp.
import os,gzip,glob,json,subprocess,time,urllib.request,re
W=os.path.expanduser('~/goinfer-work/pf11/'); S=W+'docs/measurements/pf10-steel-vs-fused-gate-2026-12-18/'
docs=[gzip.open(p,'rt').read() for p in sorted(glob.glob(S+'prompts/*')) if re.search(r'\.(txt|md)\.gz$',p)]
G=os.path.expanduser('~/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf')
def post(u,b): return json.load(urllib.request.urlopen(urllib.request.Request(u,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=900))
def up(cmd,url,log):
    p=subprocess.Popen(cmd,stdout=open(W+log,'w'),stderr=subprocess.STDOUT)
    for _ in range(240):
        try: urllib.request.urlopen(url,timeout=2).read(); return p
        except Exception: time.sleep(.5)
    raise SystemExit('no server')
text={}
for name,x in (('default',[]),('exact-prefill',['--exact-prefill']),('kv f32',['--kv','f32'])):
    p=up([W+'serve-B','--model',G,'--backend','metal','--quant','q4k','--ctx','4096','--addr','127.0.0.1:18096',*x],'http://127.0.0.1:18096/v1/models','doc5.log')
    try:
        for i in (3,4,5):
            if i not in text:
                chars=int(3900*2.2)
                for _ in range(8):
                    q=f'Document {i}. Summarize what follows.\n\n'+docs[i][:chars]
                    n=post('http://127.0.0.1:18096/v1/chat/completions',{'messages':[{'role':'user','content':q}],'temperature':0,'max_tokens':1})['usage']['prompt_tokens']
                    if abs(n-3900)<=39: break
                    chars=int(chars*3900/n)
                text[i]=q
            r=post('http://127.0.0.1:18096/v1/chat/completions',{'messages':[{'role':'user','content':text[i]}],'temperature':0,'max_tokens':64})
            print(name,i,r['usage']['prompt_tokens'],repr(r['choices'][0]['message']['content']),flush=True)
    except urllib.error.HTTPError as e: print(name,e.code,e.read()[:300])
    finally: p.terminate(); p.wait()
p=up([W+'llama-8931/build/bin/llama-server','-m',G,'-c','4096','-np','1','-t','8','--host','127.0.0.1','--port','18097'],'http://127.0.0.1:18097/health','doc5-l.log')
try:
    for i,q in text.items():
        ids=[1]+post('http://127.0.0.1:18097/tokenize',{'content':'<|user|>\n'+q+'<|end|>\n<|assistant|>\n','add_special':False})['tokens']
        print('llama.cpp window',i,len(ids),repr(post('http://127.0.0.1:18097/completion',{'prompt':ids,'temperature':0,'n_predict':64})['content']),flush=True)
finally: p.terminate(); p.wait()
