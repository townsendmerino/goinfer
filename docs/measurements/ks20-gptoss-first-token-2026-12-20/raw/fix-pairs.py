#!/usr/bin/env python3
"""fix-pairs.py: gpt-oss 20B's first token with the activation split over the cores (fix) against the same tree without it (base).
Both servers stay up; each pair sends both the same new 517-token prompt (16 tokens out, greedy, logprobs on), in the order A B B A over
pairs; time is the server's own ttft. Every reply is compared whole: text, reasoning and every logprob.
Rule, written before the run: merge only if every pair's replies and logprobs are identical, the fix's peak resident memory is not higher than
the base's (the two medians of three fresh servers, one prompt each, within their own spread), and at least 9 of the 10 pairs at 32 threads are faster, with
clock boost as users run it (on). Slower or mixed: not merged. The 5 pairs at 12 threads are a reading only. A cell that starts with load1 over 8 is void."""
import json,os,re,signal,statistics as st,subprocess,threading,time,urllib.error,urllib.request
H=os.path.expanduser('~'); D=H+'/goinfer-bench/ks20-fix-2026-12-20'; G=H+'/models/gpt-oss-20b-MXFP4'
P=json.load(open(H+'/goinfer-bench/pt17-x86-2026-12-19/prompts-g20-512.json'))['G20:512']['text']
rd=lambda p: open(p).read(); say=lambda *a: print(*a,flush=True); port=18320; n=0
def vm(pid,k): return int(re.search(k+r':\s+(\d+)',rd(f'/proc/{pid}/status'))[1])/1024
def ticks(): return [[int(x) for x in l.split()[1:9]] for l in rd('/proc/stat').splitlines() if l[:3]=='cpu' and l[3].isdigit()]
class Clock(threading.Thread):
    def __init__(s): super().__init__(daemon=True); s.t=[]; s.on=True; s.start()
    def run(s):
        a=ticks()
        while s.on:
            time.sleep(.25); b=ticks(); m=[float(l.split(':')[1]) for l in rd('/proc/cpuinfo').splitlines() if l.startswith('cpu MHz')]
            w=[1-((y[3]+y[4])-(x[3]+x[4]))/max(1,sum(y)-sum(x)) for x,y in zip(a,b)]; a=b
            if sum(w)>.5: s.t.append(sum(p*q for p,q in zip(w,m))/sum(w)/1000)
class Srv:
    def __init__(s,arm,width,tag):
        global port
        port+=1; s.port=port; s.log=f'{D}/logs/{tag}-{arm}.log'
        s.p=subprocess.Popen([f'{D}/bin/serve-{arm}','-model',f'bench={G}.gguf','-backend','cpu','-addr',f'127.0.0.1:{port}','-ctx','4096','-quant','int4','-log-requests'],stdout=open(s.log,'w'),stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1',GOMAXPROCS=str(width)),start_new_session=True)
        for _ in range(240):
            try: urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models',timeout=2).read(); return
            except OSError:
                if s.p.poll() is not None: raise SystemExit('server stopped: '+rd(s.log)[-500:])
                time.sleep(.5)
    def ask(s,nonce):
        b=json.dumps(dict(model='bench',messages=[{'role':'user','content':f'{nonce}. {P}'}],max_tokens=16,temperature=0,seed=1,logprobs=True,top_logprobs=5)).encode()
        for _ in range(30):
            at=len(rd(s.log)); c=Clock()
            try: d=json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{s.port}/v1/chat/completions',b,{'Content-Type':'application/json'}),timeout=900)); break
            except urllib.error.HTTPError as e:
                c.on=False
                if e.code!=503: raise
                say('  503 from the memory-pressure guard, waiting'); time.sleep(10)
        else: raise SystemExit('VOID: still refused')
        c.on=False; time.sleep(.6); l=rd(s.log)[at:]
        return dict(ttft=int(re.search(r'ttft=(\d+)ms',l)[1]),reused=int(re.search(r'reused=(\d+)',l)[1]),ghz=st.median(c.t),choice=d['choices'],usage=d['usage'])
    def stop(s): os.killpg(s.p.pid,signal.SIGTERM); s.p.wait(90)
def start(what):
    for _ in range(90):
        l=float(rd('/proc/loadavg').split()[0])
        if l<=4: break
        time.sleep(5)
    say(f'\n== {what} {time.strftime("%F %T %Z")} load1 {l} MemAvailable {int(re.search(r"MemAvailable:\s+(\d+)",rd("/proc/meminfo"))[1])//1024} MiB boost {rd("/sys/devices/system/cpu/cpufreq/boost").strip()}')
    if l>8: raise SystemExit('VOID: load')
def pairs(width,k):
    global n
    start(f'{k} pairs, {width} threads'); S={a:Srv(a,width,f'w{width}') for a in ('base','fix')}; q=[]
    try:
        for a in S: S[a].ask('warm')
        for i in range(k):
            n+=1; r={}
            for a in (('base','fix') if i%2==0 else ('fix','base')): r[a]=S[a].ask(f'P{n}'); time.sleep(3)
            b,f=r['base'],r['fix']; same=b['choice']==f['choice']; q.append(b['ttft']/f['ttft'])
            nlp=len(((b['choice'][0].get('logprobs') or {}).get('content')) or [])
            say(f"pair {i+1:2d} {'AB' if i%2==0 else 'BA'} base {b['ttft']} ms {b['ghz']:.2f} GHz | fix {f['ttft']} ms {f['ghz']:.2f} GHz | base/fix {q[-1]:.3f} | reply and logprobs {'IDENTICAL' if same else 'DIFFERENT'} ({b['usage']['prompt_tokens']}+{b['usage']['completion_tokens']} tokens, {nlp} logprob entries) | reused {b['reused']},{f['reused']}")
            if not same: json.dump(r,open(f'{D}/diff-w{width}-{i+1}.json','w'))
        say(f"w{width}: median base/fix {st.median(q):.3f}, range {min(q):.3f}-{max(q):.3f}, faster in {sum(x>1 for x in q)} of {k}"); say('peak resident MiB, same process throughout: '+', '.join(f"{a} {vm(S[a].p.pid,'VmHWM'):.0f} (anonymous now {vm(S[a].p.pid,'RssAnon'):.0f}, swap {vm(S[a].p.pid,'VmSwap'):.0f})" for a in S))
    finally:
        for a in S: S[a].stop()
def rss():
    start('peak memory, fresh servers, one prompt each'); R={'base':[],'fix':[]}
    for i in range(3):
        for a in (('base','fix') if i%2==0 else ('fix','base')):
            s=Srv(a,32,f'rss{i}')
            try: s.ask('rss'); R[a].append((vm(s.p.pid,'VmHWM'),vm(s.p.pid,'RssAnon')))
            finally: s.stop()
    for a in R: say(f"{a}: peak resident {[round(x) for x,_ in R[a]]} MiB, median {st.median(x for x,_ in R[a]):.0f}; anonymous after {[round(y) for _,y in R[a]]}")
subprocess.run(f'cat {G}.int4.cpu-amd64.v19.giw > /dev/null',shell=True)
pairs(32,10); pairs(12,5); rss(); say('\nALL DONE '+time.strftime('%T %Z'))
