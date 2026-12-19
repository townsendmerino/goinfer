# lcpp-window.py LLAMA_SERVER OUT_JSON: reply-by-depth.py's questions asked of a llama.cpp build that applies the window (7eb23840e), CPU only.
import sys,os,gzip,subprocess,time,json,urllib.request
D=os.path.expanduser('~/goinfer-work/pf11/docs/measurements/pf10-steel-vs-fused-gate-2026-12-18/prompts/')
doc=gzip.open(D+'p05.txt.gz','rt').read()
U='http://127.0.0.1:18097'
def post(path,b):
    return json.load(urllib.request.urlopen(urllib.request.Request(U+path,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=900))
p=subprocess.Popen([sys.argv[1],'-m',os.path.expanduser('~/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf'),'-c','4096','-np','1','-t','8','--host','127.0.0.1','--port','18097'],stdout=open(sys.argv[2]+'.server.log','w'),stderr=subprocess.STDOUT)
out=[]
try:
    for _ in range(240):
        try: urllib.request.urlopen(U+'/health',timeout=2).read(); break
        except Exception: time.sleep(1)
    for chars in (2400,6000,7000,9000):
        q=f'Text {chars}:\n'+doc[:chars]+'\n\nIn one plain English sentence, what is the text above about?'
        text='<|user|>\n'+q+'<|end|>\n<|assistant|>\n'
        ids=[1]+post('/tokenize',{'content':text,'add_special':False})['tokens']
        t=time.time()
        r=post('/completion',{'prompt':ids,'temperature':0,'n_predict':48,'n_probs':1,'cache_prompt':False})
        gen=post('/tokenize',{'content':r['content'],'add_special':False})['tokens']
        out.append({'chars':chars,'prompt_ids':ids,'content':r['content'],'content_ids':gen,'probs':r.get('completion_probabilities')})
        print(len(ids),r['tokens_evaluated'],round(time.time()-t),'s',repr(r['content'][:230]),flush=True)
        json.dump(out,open(sys.argv[2],'w'))
finally: p.terminate(); p.wait()
