# reuse2.py SERVER LOG [flags]: one conversation of three turns, then a second one, then the first again (two slots hold both).
import sys,os
sys.argv_saved=sys.argv
src=open(os.path.expanduser('~/goinfer-work/pf11/reuse.py')).read().split("p=start(sys.argv[2])")[0]
exec(src)
p=start(sys.argv[2],*sys.argv[3:])
try:
    c0,c1=first(docs[0]),first(docs[1])
    def turn(tag,c):
        a,n,k,s=ask(c); c+=[{'role':'assistant','content':a},Q]; print(tag,'prompt',n,'cached',k,f'{s:.1f}s',repr(a[:110]),flush=True)
    turn('a1',c0); turn('a2',c0); turn('a3',c0); turn('b1',c1); turn('b2',c1); turn('a4',c0)
finally: p.terminate(); p.wait()
