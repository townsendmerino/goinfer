# write the window file analyse.py reads: the pass's "ks20 begin"/"end" log events, from the trace itself
import subprocess,sys,json,re
for tag in sys.argv[1:]:
    b=e=None
    for l in subprocess.run(['go','tool','trace','-d=parsed',f'out/{tag}.trace'],capture_output=True,text=True).stdout.splitlines():
        if 'ks20' in l and 'Log' in l:
            t=int(l.split('Time=')[1].split()[0])
            if 'begin' in l: b=t
            elif 'end' in l: e=t
    json.dump({'gens':[{'prefill':[b,e],'decode':[e,e],'n':2}]},open(f'out/{tag}.json','w')); print(tag,(e-b)/1e6,'ms')
