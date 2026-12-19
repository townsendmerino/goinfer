# lcpp-depth.py LLAMA_SERVER: reply-by-depth.py's questions, asked of llama.cpp with the same GGUF. Run from this directory.
import sys,os,gzip,subprocess,time,json,urllib.request
doc=gzip.open('prompts/p05.txt.gz','rt').read()
p=subprocess.Popen([sys.argv[1],'-m',os.path.expanduser('~/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf'),'-c','4096','-np','1','-ngl','99','--host','127.0.0.1','--port','18097'],stdout=open(os.path.expanduser('~/goinfer-work/tmp/lcpp-depth.log'),'w'),stderr=subprocess.STDOUT)
try:
    for _ in range(120):
        try: urllib.request.urlopen('http://127.0.0.1:18097/health',timeout=2).read(); break
        except Exception: time.sleep(1)
    for chars in (2400,6000,7000,9000):
        b={'messages':[{'role':'user','content':f'Text {chars}:\n'+doc[:chars]+'\n\nIn one plain English sentence, what is the text above about?'}],'temperature':0,'max_tokens':48}
        r=json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:18097/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=200))
        print(r['usage']['prompt_tokens'],repr(r['choices'][0]['message']['content'][:170]),flush=True)
finally: p.terminate(); p.wait()
