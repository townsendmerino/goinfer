# Compare a rebuilt .giw with its v17 original: parse each header (frame, magic, version, id, config, quant label, pad to 16
# within the blob), then compare everything after the header byte for byte. v18 changes no layout, so the payloads should be
# identical except the weights CRC (4 bytes); the config JSON may differ in length (fields added to the config struct since).
import sys,os,struct,json
def hdr(p):
    b=open(p,"rb").read(1<<22)
    i=b.find(b"GINFW"); o=i+5
    v=struct.unpack_from("<I",b,o)[0]; o+=4
    out=[]
    for _ in range(3):
        n=struct.unpack_from("<I",b,o)[0]; o+=4; out.append(b[o:o+n]); o+=n
    o=i+((o-i+15)//16)*16
    return v,out,o
a,b=sys.argv[1],sys.argv[2]
va,ha,oa=hdr(a); vb,hb,ob=hdr(b)
sa,sb=os.path.getsize(a),os.path.getsize(b)
print(f"old v{va} size {sa} payload@{oa}; new v{vb} size {sb} payload@{ob}; payload sizes {sa-oa} vs {sb-ob} {'SAME' if sa-oa==sb-ob else 'DIFFER'}")
print(f"id same: {ha[0]==hb[0]}; quant label same: {ha[2]==hb[2]}")
ca,cb=json.loads(ha[1]),json.loads(hb[1])
dk=[k for k in set(ca)|set(cb) if ca.get(k)!=cb.get(k)]
print(f"config keys differing: {sorted(dk)[:20]}")
fa,fb=open(a,"rb"),open(b,"rb"); fa.seek(oa); fb.seek(ob)
off=0; nd=0; first=[]; N=64<<20
while True:
    x=fa.read(N); y=fb.read(N)
    if not x and not y: break
    if x!=y:
        for i in range(min(len(x),len(y))):
            if x[i]!=y[i]:
                nd+=1
                if len(first)<8: first.append(off+i)
                if nd>1000: break
        nd+=abs(len(x)-len(y))
    off+=max(len(x),len(y))
    if nd>1000: break
tail=(sa-oa)
print(f"payload differing bytes: {nd}{' (over 1000; stopped)' if nd>1000 else ''}; first payload offsets: {first} (payload length {tail})")
