# reply-by-depth.py SERVER LOG [server flags]: the same question over growing prompts on one server; prints the greedy reply at each depth.
import sys,os,gzip,subprocess,time,json,urllib.request
binary,log=sys.argv[1:3]
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'prompts','')
doc=gzip.open(D+'p05.txt.gz','rt').read()
p=subprocess.Popen([binary,'--model',os.path.expanduser('~/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf'),'--backend','metal','--quant','q4k','--ctx','4096','--addr','127.0.0.1:18096',*sys.argv[3:]],stdout=open(log,'w'),stderr=subprocess.STDOUT)
try:
    for _ in range(240):
        try: urllib.request.urlopen('http://127.0.0.1:18096/v1/models',timeout=2).read(); break
        except OSError: time.sleep(.5)
    for chars in (2400,4000,4600,5000,5400,6000,7000,9000):
        b={'messages':[{'role':'user','content':f'Text {chars}:\n'+doc[:chars]+'\n\nIn one plain English sentence, what is the text above about?'}],'temperature':0,'max_tokens':48}
        try: r=json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:18096/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=300))
        except urllib.error.HTTPError as e: print(chars,e.code,e.read()[:200]); continue
        print(r['usage']['prompt_tokens'],repr(r['choices'][0]['message']['content'][:170]),flush=True)
finally: p.terminate(); p.wait()
