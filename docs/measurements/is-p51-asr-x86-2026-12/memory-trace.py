"""Untimed. One server a build with the collector's trace on: the warm-up and then all 73 clips, one at a time, VmHWM and VmRSS read after each."""
import json,os,subprocess,sys,time,urllib.request
W=os.path.expanduser("~/goinfer-work/is-p51/"); src=open(W+"served_ab.py").read().split("first, pairs, hwm, bad")[0]; os.makedirs(W+"mw",exist_ok=True)
ARMS=sys.argv[1:]
for m in("whisper-large-v3-turbo","whisper-small"):
    model=os.path.expanduser("~/models/"+m)
    for arm in ARMS:
        b=W+"serve-n-"+arm; sys.argv=["x","/dev/null",b,b,model,"whisper"]; g={}; exec(src,g); log=W+f"mw/{m}.{arm}.gctrace"
        p=subprocess.Popen([b,"--model",model,"--backend","cpu","--addr","127.0.0.1:18292","--ctx","4096"],stdout=subprocess.DEVNULL,stderr=open(log,"w"),env={**os.environ,"CUDA_VISIBLE_DEVICES":"","GODEBUG":"gctrace=1"})
        def mem():
            s=dict(l.split(":",1) for l in open(f"/proc/{p.pid}/status")); return [int(s[k].split()[0])//1024 for k in("VmHWM","VmRSS")]+[sum(l.startswith("gc ") for l in open(log))]
        try:
            for _ in range(600):
                try: urllib.request.urlopen("http://127.0.0.1:18292/v1/models",timeout=2).read(); break
                except OSError: time.sleep(0.1)
            got=[]; rows=[["ready"]+mem()]; g["req"](g["WARM"]); rows.append(["warm-up"]+mem())
            for i,c in enumerate(g["CLIPS"]): got.append(g["req"](c)[1]); rows.append([i+1]+mem())
        finally: p.terminate(); p.wait()
        json.dump(dict(rows=rows,got=got),open(W+f"mw/{m}.{arm}.json","w")); print(m,arm," ".join(f"{r[0]}:{r[1]}/gc{r[3]}" for r in rows if r[0] in("ready","warm-up",1,2,3,5,8,10,12,15,20,25,30,40,50,60,73)),flush=True)
    if "main" in ARMS and "back" in ARMS:
        x,y=[json.load(open(W+f"mw/{m}.{a}.json"))["got"] for a in("main","back")]; print("TEXT",m,"equal",sum(p==q for p,q in zip(x,y)),"of",len(x),len(y),flush=True)
print("MEMWALKDONE")
