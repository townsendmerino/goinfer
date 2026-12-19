# Untimed: every load of the x86 CPU job with the suite's argv and context, each model's three token counts, and phi3-mini's reply to a real ~3,244-token question.
import os,sys,json,subprocess,time,gzip,urllib.request,re,signal
H=os.path.expanduser('~'); P=H+'/goinfer-bench/peers'; W=H+'/goinfer-bench/pt17-x86-2026-12-19'; R=os.environ['GOINFER_REPO']  # a checkout, for scripts/prompts.json and the document
OUT=W+'/smoke'; os.makedirs(OUT,exist_ok=True)
pr=json.load(open(R+'/scripts/prompts.json'))
M={'0.5B':(H+'/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf','q05','int4'),'1.5B':(H+'/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf','q15','int4'),'phi3-mini':(H+'/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf','p3m-local','q4k')}
doc=gzip.open(R+'/docs/measurements/pf10-steel-vs-fused-gate-2026-12-18/prompts/p05.txt.gz','rt').read()
Q='Text 9000:\n'+doc[:9000]+'\n\nIn one plain English sentence, what is the text above about?'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1'); env.pop('LD_LIBRARY_PATH',None); env.pop('GOMAXPROCS',None)
def ask(url,body,ollama):
    r=urllib.request.urlopen(urllib.request.Request(url,json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=600)
    d=json.load(r)
    return (d['message']['content'],d.get('prompt_eval_count'),d.get('eval_count')) if ollama else (d['choices'][0]['message']['content'],d['usage']['prompt_tokens'],d['usage']['completion_tokens'])
for eng in sys.argv[1].split(','):
  for m in sys.argv[2].split(','):
    path,tag,q=M[m]; log=open(f'{OUT}/{eng}-{m}.log','w'); e=dict(env); port=18297; ol=eng.startswith('ollama')
    if eng=='goinfer': a=[W+'/bin/serve-cpu-v0.27.0','-model','bench='+path,'-backend','cpu','-addr',f'127.0.0.1:{port}','-ctx','4096','-quant',q]
    elif eng=='llamacpp': a=[P+'/llama.cpp-v1.2.0/build/bin/llama-server','--model',path,'--port',str(port),'--host','127.0.0.1','--ctx-size','4096','-ngl','0']
    else:
        a=[{'ollama':P+'/ollama-0.40.24/bin/ollama','ollama_old':H+'/ollama-0325/bin/ollama'}[eng],'serve']; e.update(OLLAMA_HOST=f'127.0.0.1:{port}',OLLAMA_MODELS={'ollama':P+'/ollama-0.40.24-models','ollama_old':H+'/ollama-0325/models'}[eng])
    p=subprocess.Popen(a,stdout=log,stderr=subprocess.STDOUT,env=e,start_new_session=True)
    try:
        for _ in range(180):
            try: urllib.request.urlopen(f'http://127.0.0.1:{port}/'+('api/version' if ol else 'health' if eng=='llamacpp' else 'v1/models'),timeout=2).read(); break
            except Exception:
                if p.poll() is not None: break
                time.sleep(1)
        if p.poll() is not None: print(eng,m,'DID NOT START',flush=True); continue
        for name,text,n in [('128',pr[m+':128']['text'],1),('3900',pr[m+':3900']['text'],64)]+([('real3244',Q,48)] if m=='phi3-mini' else []):
            b={'model':tag if ol else 'bench','messages':[{'role':'user','content':text}],'stream':False}
            if ol: b['options']={'num_predict':n,'num_ctx':4096,'num_gpu':0,'temperature':0,'seed':1}
            else: b.update(max_tokens=n,temperature=0,seed=1)
            try: t,pt,ct=ask(f'http://127.0.0.1:{port}/'+('api/chat' if ol else 'v1/chat/completions'),b,ol)
            except Exception as x: t,pt,ct=repr(x),None,None
            print(eng,m,name,'prompt',pt,'out',ct,'of',n,repr((t or '')[:220]),flush=True)
        hw=0
        for pid in subprocess.run(['pgrep','-s',str(p.pid)],capture_output=True,text=True).stdout.split():
            s=open(f'/proc/{pid}/status').read(); hw+=int(re.search(r'VmHWM:\s+(\d+)',s).group(1)); sw=re.search(r'VmSwap:\s+(\d+)',s).group(1); print('   pid',pid,'VmHWM',int(re.search(r'VmHWM:\s+(\d+)',s).group(1))//1024,'MiB VmSwap',sw,'kB')
    finally:
        os.killpg(p.pid,signal.SIGTERM)
        try: p.wait(30)
        except Exception: os.killpg(p.pid,signal.SIGKILL)
