import subprocess,re,sys
def u(x):
    m=re.match(r'([\d.]+)(ms|s|min)$',x); return float(m[1])*{'ms':.001,'s':1,'min':60}[m[2]] if m else 0
for c in ['phi3-mini-512','phi3-mini-3900']:
    o=subprocess.run(['go','tool','pprof','-list','linalg.quantizeF32AVX2|linalg.quantizeRowInt8Core$','dec.test',f'window/{c}-trace.cpu'],capture_output=True,text=True).stdout
    setup=loop=0; cum=0
    for l in o.split('\n'):
        m=re.match(r'\s*(\S+)\s+(\S+)\s+(\d+):',l)
        if not m: continue
        n=int(m[3]); t=u(m[1])
        if 116<=n<=137: setup+=t
        elif 138<=n<=170: loop+=t
    print(c,'kernel setup %.2f s, loop %.2f s'%(setup,loop), re.findall(r'ROUTINE.*|.*flat, cum.*',o)[1::2])
