import os,json,subprocess,time,urllib.request,signal,sys
H=os.path.expanduser('~'); W=H+'/goinfer-bench/pt17-x86-2026-12-19'
pr=json.load(open(W+'/prompts-g20-512.json'))
for m,path in (('G20',H+'/models/gpt-oss-20b-MXFP4.gguf'),('7B',H+'/models/qwen2.5-7b-instruct-q4_k_m.gguf')):
    lp=f'{W}/fit-large/reuse-{m}.log'; port=18298
    p=subprocess.Popen([W+'/bin/serve-cpu-v0.27.0','-model','bench='+path,'-backend','cpu','-addr',f'127.0.0.1:{port}','-ctx','4096','-quant','int4','-log-requests'],stdout=open(lp,'w'),stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1'),start_new_session=True)
    def ask(msgs,n,name):
        b=dict(model='bench',messages=msgs,max_tokens=n,temperature=0,seed=1)
        d=json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=600))
        time.sleep(.5); print(m,name,d['usage'],'|',open(lp).read().strip().splitlines()[-1][:230],flush=True); return d['choices'][0]['message']['content'] or ''
    try:
        for _ in range(300):
            try: urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models',timeout=2).read(); break
            except Exception: time.sleep(1)
        u=lambda t:[{'role':'user','content':t}]; P=pr[m+':512']['text']
        ask(u('A1. '+P),1,'one token, first'); ask(u('A1. '+P),1,'one token, same prompt again'); ask(u('A1. '+P+'\nNow summarize the main points in two sentences.'),1,'one token, prompt + a line')
        ask(u('B1. '+P),200,'200 tokens, first'); r=ask(u('B1. '+P),200,'200 tokens, same prompt again')
        ask(u('B1. '+P)+[{'role':'assistant','content':r},{'role':'user','content':'Say that in five words.'}],60,'a real second turn')
    finally:
        os.killpg(p.pid,signal.SIGTERM); p.wait(45)
