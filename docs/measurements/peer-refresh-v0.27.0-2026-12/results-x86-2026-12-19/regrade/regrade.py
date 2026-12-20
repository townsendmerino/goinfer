# Re-applies the registered Linux swap rule (process scope) to copies of the recorded files: a session is void when its server's own peak VmSwap is above 0 or unread.
import json,sys,os
src,dst=sys.argv[1:]; os.makedirs(dst,exist_ok=True); n=0
def fix(c,who):
    global n
    sw=c.get('swap'); mem=c.get('mem') or {}
    if not sw or not sw.get('swap_void'): return
    v=mem.get('server_swap_peak_mib'); assert not sw.get('swap_killed')
    if v==0: print('cleared',who,'|',sw['swap_void'],'| server VmSwap peak',v); sw['swap_void']=None; n+=1
    else: print('KEPT',who,v)
d=json.load(open(src+'/decode.json'))
for r in d:
    if 'counts' in r: fix(r['counts'],(r['model'],r['engine'],r['depth'],r['config']))
json.dump(d,open(dst+'/decode.json','w'))
p=json.load(open(src+'/prefill.json'))
for c in p['cells']:
    for e in p['header']['engines']:
        if isinstance(c.get(e),dict): fix(c[e],(c.get('model'),e,c.get('K') or c.get('depth')))
json.dump(p,open(dst+'/prefill.json','w')); print(n,'marks cleared')
