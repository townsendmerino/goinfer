#!/usr/bin/env python3
"""LC4c: one server a cell, one request (r1) or r1..r4. usage: drive.py OUTDIR cell [cell...]; run under the timing lock."""
import json,os,subprocess,sys,time,urllib.request,hashlib
H=os.path.expanduser('~'); W=H+'/goinfer-bench/lc-peer-2027-01'; M=H+'/models/qwen3.6-35b-a3b-q4_k_m.gguf'
LL=H+'/goinfer-bench/peers/llama.cpp-v1.3.0/build-cuda/bin/llama-server'; P=H+'/goinfer-bench/pt17-cuda-2026-12-13/prompts/'
FIT='-cmoe --moe-cache-mib 2708 --moe-cache-host-mib 0 --moe-cache-cpu-share 0.00 -lm none -t 16 -tb 16'
def ll(a): return [LL,'--model',M,'--port','18088','--host','127.0.0.1','--ctx-size','32768']+a.split(),{},18088
def gi(chunk=None,slots=None,**env):
    a=[W+'/bin/serve-cuda','-addr','127.0.0.1:18087','-ctx','32768','-backend','cuda','-quant','int4','-moe-cache-experts','-model','m='+M,'-log-requests']
    if slots: a+=['-moe-cache-slots',str(slots)]
    e=dict(env)
    if chunk: e['GOINFER_PREFILL_CHUNK']=str(chunk)
    return a,e,18087
CELLS={'L-def':ll(''),'L-ub4096':ll('-ub 4096 -b 4096'),'L-fit':ll('--moe-cache-fit'),'L-fit-ub512':ll(FIT+' -ub 512 -b 512'),
 'L-nocache-pinned-ub4096':ll('-cmoe -lm none -t 16 -tb 16 -ub 4096 -b 4096'),
 'G-def':gi(),'G-512':gi(512),'G-1024':gi(1024),'G-2048':gi(2048),'G-4096':gi(4096),'G-prof':gi(GOINFER_MOE_CACHE_PROF='1')}
def cell(name):
    b=name.split('@')
    if b[0] not in CELLS and b[0].startswith('G-'): return gi(int(b[0][2:]),int(b[1]) if len(b)>1 else None)
    if len(b)>1: return gi(int(b[0][2:]),int(b[1]))
    return CELLS[name]
def status(pid,k):
    try:
        for l in open(f'/proc/{pid}/status'):
            if l.startswith(k+':'): return int(l.split()[1])/1024
    except OSError: pass
def dev(pid):
    o=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout
    for l in o.splitlines():
        a=l.split(', ')
        if a[0]==str(pid): return int(a[1])
out=sys.argv[1]; os.makedirs(out,exist_ok=True)
for i,name in enumerate(sys.argv[2:]):
    full=name.endswith('+r4'); nm=name[:-3] if full else name
    argv,env,port=cell(nm); tag=f'{time.strftime("%H%M%S")}-{name}'
    t=time.time()
    while os.getloadavg()[0]>4 and time.time()-t<180: time.sleep(3)
    la=os.getloadavg()[0]; av=int([l for l in open('/proc/meminfo') if l.startswith('MemAvailable')][0].split()[1])//1024
    log=open(f'{out}/{tag}.log','w'); pr=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,**env})
    r=dict(cell=name,tag=tag,env=env,argv=argv,load1=round(la,2),mem_available_mib=av,start=time.strftime('%F %T %Z'),reqs=[])
    try:
        up=False; t=time.time()
        while time.time()-t<240 and pr.poll() is None:
            try:
                if urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=2).status==200: up=True; break
            except Exception: time.sleep(.5)
        r['ready_s']=round(time.time()-t,1); r['up']=up
        if up:
            time.sleep(2); s0=status(pr.pid,'VmSwap')
            for f,n in ([('p16384',1),('p24576',1),('p26624',1),('p26624',64)] if full else [('p16384',1)]):
                body=json.dumps(dict(model='m',prompt=open(P+f+'.txt').read(),max_tokens=n,temperature=0,seed=1)).encode()
                pk=[0,0]; t=time.time()
                import threading
                res={}
                def go():
                    try:
                        q=urllib.request.Request(f'http://127.0.0.1:{port}/v1/completions',body,{'Content-Type':'application/json'})
                        t0=time.time(); d=json.loads(urllib.request.urlopen(q,timeout=300).read()); res.update(wall=time.time()-t0,usage=d.get('usage'),sha=hashlib.sha256(d['choices'][0]['text'].encode()).hexdigest()[:16],timings=d.get('timings'))
                    except Exception as e: res['error']=repr(e)+(e.read().decode()[:400] if hasattr(e,'read') else '')
                th=threading.Thread(target=go); th.start()
                while th.is_alive():
                    pk[0]=max(pk[0],status(pr.pid,'VmSwap') or 0); pk[1]=max(pk[1],dev(pr.pid) or 0); th.join(.5)
                res.update(req=f,n=n,swap_peak_mib=pk[0],dev_peak_mib=pk[1]); r['reqs'].append(res)
            r['swap_start_mib']=s0; r['hwm_mib']=status(pr.pid,'VmHWM')
            r['void']=max(x['swap_peak_mib'] for x in r['reqs'])>(s0 or 0) or la>8
    finally:
        pr.terminate()
        try: pr.wait(60)
        except subprocess.TimeoutExpired: pr.kill(); pr.wait()
        log.close()
    open(f'{out}/cells.jsonl','a').write(json.dumps(r)+'\n')
    print(name,'up',r.get('up'),'load',r['load1'],'void',r.get('void'),[(round(x.get('wall',0),2),x.get('sha'),x['dev_peak_mib'],x.get('error')) for x in r['reqs']],flush=True)
