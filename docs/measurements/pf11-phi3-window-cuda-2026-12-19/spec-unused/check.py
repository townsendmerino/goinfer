# check.py MODEL CTX [think]: one server with --spec off and one with --spec ngram, same build; startup lines, two streamed clients at once, and (think) small max_tokens.
import subprocess,sys,time,urllib.request,os,json,threading,re
O=os.path.dirname(os.path.abspath(__file__)); m=sys.argv[1]; ctx=sys.argv[2]; think='think' in sys.argv; U='http://127.0.0.1:18097'; name=m.split('/')[-1][:28]; R={}
def post(msgs,n,stream=False,**k):
    b=json.dumps({'messages':msgs,'max_tokens':n,'temperature':0,'stream':stream,**k}).encode()
    return urllib.request.urlopen(urllib.request.Request(U+'/v1/chat/completions',b,{'Content-Type':'application/json'}),timeout=600)
for arm,x in (('off',[]),('on',['--spec','ngram'])):
    log=f'{O}/check-{name}-{arm}.log'
    p=subprocess.Popen([O+'/bin/serve-cuda','--model',os.path.expanduser('~/models/'+m),'--backend','cuda','--quant','int4','--ctx',ctx,'--addr','127.0.0.1:18097','--log-requests',*x],stdout=open(log,'w'),stderr=subprocess.STDOUT)
    while p.poll() is None:
        try: urllib.request.urlopen(U+'/v1/models',timeout=2).read(); break
        except Exception: time.sleep(1)
    if p.poll() is not None: print(arm,'did not start:',open(log).read()[-400:]); sys.exit(1)
    r={'start':[re.sub(r'budget [\d.]+ GiB, [\d.]+ GiB left','budget …',l.strip()) for l in open(log) if any(k in l for k in('fit:','KV plan','concurrency:','features:','decode path','windowed KV','prefill width'))]}
    try:
        post([{'role':'user','content':'Say hi.'}],8).read()
        T=[[],[]]; text=['','']
        def go(i,q):
            for l in post([{'role':'user','content':q}],160,True):
                l=l.decode().strip()
                if l.startswith('data: {'):
                    d=json.loads(l[6:])['choices']
                    if d:
                        s=(d[0]['delta'].get('content') or '')+(d[0]['delta'].get('reasoning_content') or '')
                        if s: T[i].append(time.time()); text[i]+=s
        th=[threading.Thread(target=go,args=a) for a in((0,'List twenty animals with one sentence about each.'),(1,'Explain how a bicycle stays upright, in detail.'))]
        [t.start() for t in th]; [t.join() for t in th]
        lo,hi=max(T[0][0],T[1][0]),min(T[0][-1],T[1][-1]); both=sorted([(t,0) for t in T[0]]+[(t,1) for t in T[1]])
        r['overlap']={'chunks':[len(T[0]),len(T[1])],'both_streaming_s':round(hi-lo,2),'span_s':round(both[-1][0]-both[0][0],2),'switches':sum(a[1]!=b[1] for a,b in zip(both,both[1:]))}; r['text']=text
        if think:
            r['think']=[]
            for n in (16,48,120,400):
                d=json.load(post([{'role':'user','content':'What is 17 times 23?'}],n)); c=d['choices'][0]
                r['think'].append([n,c['finish_reason'],d['usage']['completion_tokens'],c['message'].get('content'),c['message'].get('reasoning_content')])
    finally: p.terminate(); p.wait(60)
    R[arm]=r; print(arm,json.dumps({k:v for k,v in r.items() if k not in('text','think')},indent=1)[:2600])
    for t in r.get('think',[]): print('  max_tokens',t[0],t[1],'used',t[2],'| content',repr(t[3])[:70],'| reasoning',len(t[4] or ''),'chars',repr((t[4] or '')[-40:]))
json.dump(R,open(f'{O}/check-{name}.json','w'),indent=1)
a,b=R['off'],R['on']; print('SAME startup but features:',[l for l in a['start'] if 'features' not in l]==[l for l in b['start'] if 'features' not in l],'| same two replies:',a['text']==b['text'],'| same thinking cuts:',a.get('think')==b.get('think') if think else 'n/a')
