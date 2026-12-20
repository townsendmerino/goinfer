#!/usr/bin/env python3
"""run.py: KS20's passes. One server a cell, one-token replies to PT17's 512-token prompts, a different first word each time so nothing is reused.
Cell = model, GOMAXPROCS, plain|prof. The instrumented server prints each prefill's split; prof adds an execution trace and a CPU profile."""
import urllib.error,os,json,subprocess,time,urllib.request,signal,threading,statistics as st
H=os.path.expanduser('~'); D=H+'/goinfer-bench/ks20-2026-12-20'; W=H+'/goinfer-bench/pt17-x86-2026-12-19'
pr=json.load(open(W+'/prompts-g20-512.json')); M={'G20':H+'/models/gpt-oss-20b-MXFP4.gguf','7B':H+'/models/qwen2.5-7b-instruct-q4_k_m.gguf'}
def rd(p): return open(p).read()
def swap(pid): return int(next(l for l in rd(f'/proc/{pid}/status').splitlines() if l.startswith('VmSwap')).split()[1])//1024
def ticks(): return [[int(x) for x in l.split()[1:9]] for l in rd('/proc/stat').splitlines() if l[:3]=='cpu' and l[3].isdigit()]
class Clock(threading.Thread):
    def __init__(s): super().__init__(daemon=True); s.t=[]; s.on=True; s.start()
    def run(s):
        a=ticks()
        while s.on:
            time.sleep(.25); b=ticks(); m=[float(l.split(':')[1]) for l in rd('/proc/cpuinfo').splitlines() if l.startswith('cpu MHz')]
            w=[1-((y[3]+y[4])-(x[3]+x[4]))/max(1,sum(y)-sum(x)) for x,y in zip(a,b)]; a=b
            if sum(w)>.5: s.t.append((sum(w),sum(p*q for p,q in zip(w,m))/sum(w)/1000))
n=0
def cell(tag,model,width,kind,reps):
    global n
    for _ in range(90):
        l=float(rd('/proc/loadavg').split()[0])
        if l<=4: break
        time.sleep(5)
    av=int(next(x for x in rd('/proc/meminfo').splitlines() if x.startswith('MemAvailable')).split()[1])//1024
    print(f'\n=== {tag} {model} width {width} {kind} {time.strftime("%T %Z")} load1 {l} MemAvailable {av} MiB boost {rd("/sys/devices/system/cpu/cpufreq/boost").strip()}',flush=True)
    if l>8 or av<16000: print('VOID: load or memory at the start'); return
    subprocess.run('cat '+M[model][:-5]+'.int4.cpu-amd64.v19.giw > /dev/null',shell=True)  # the weights in the page cache
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1',KS20='1',GOMAXPROCS=str(width))
    if kind=='prof': env['KS20_PROF']=f'{D}/out/{tag}'
    lp=f'{D}/logs/{tag}.log'; port=18310
    p=subprocess.Popen([D+'/bin/serve-ks20','-model','bench='+M[model],'-backend','cpu','-addr',f'127.0.0.1:{port}','-ctx','4096','-quant','int4','-log-requests'],stdout=open(lp,'w'),stderr=subprocess.STDOUT,env=env,start_new_session=True)
    try:
        for _ in range(600):
            try: urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models',timeout=2).read(); break
            except Exception:
                if p.poll() is not None: print('server stopped:',rd(lp)[-600:]); return
                time.sleep(.5)
        for i in range(reps+1):
            n+=1; c=Clock(); at=len(rd(lp))
            b=dict(model='bench',messages=[{'role':'user','content':f'K{n}. '+pr[model+':512']['text']}],max_tokens=1,temperature=0,seed=1)
            rq=lambda: json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=600))
            for w in range(30):   # the server's memory-pressure guard refuses (503) until the pressure clears: wait for it
                t0=time.time()
                try: d=rq(); t1=time.time(); break
                except urllib.error.HTTPError as e:
                    if e.code!=503: raise
                    print(f'  503 from the pressure guard, waiting ({w})',flush=True); time.sleep(10)
            else: print('VOID: still refused'); return
            c.on=False; time.sleep(.6)
            k=c.t; print(f'--- {tag} rep {i}{" (warm-up, not read)" if i==0 else ""} request_ms {1000*(t1-t0):.1f} start_unix_ms {int(1000*t0)} end_unix_ms {int(1000*t1)} tokens {d["usage"]["prompt_tokens"]}+{d["usage"]["completion_tokens"]} busy {st.median(x for x,_ in k):.1f} GHz {st.median(g for _,g in k):.2f} swap {swap(p.pid)} MiB')
            print(rd(lp)[at:].strip(),flush=True); time.sleep(2)
    finally:
        os.killpg(p.pid,signal.SIGTERM); p.wait(60)
t=time.time()
cell('g20-w32-a','G20',32,'plain',3); cell('g20-w12-a','G20',12,'plain',3)
cell('g20-w32-prof','G20',32,'prof',2); cell('g20-w12-prof','G20',12,'prof',1)
cell('7b-w32','7B',32,'plain',3); cell('7b-w12','7B',12,'plain',3)
cell('g20-w12-b','G20',12,'plain',3); cell('g20-w32-b','G20',32,'plain',3)
print(f'\nALL DONE {time.time()-t:.0f} s')
