import sys,struct
for p in sys.argv[1:]:
    f=open(p,"rb"); frame=f.read(64); b=frame+f.read(1<<20)
    i=b.find(b"GINFW"); o=i+5
    v=struct.unpack_from("<I",b,o)[0]; o+=4
    def s():
        global o
        n=struct.unpack_from("<I",b,o)[0]; o+=4; r=b[o:o+n]; o+=n; return r
    ident=s().decode(); cfg=s(); q=s().decode()
    o=(o+15)//16*16 if False else o
    # padding to 16 relative to blob start (i)
    rel=o-i; rel=(rel+15)//16*16; o=i+rel
    kind=b[o]
    print(f"{p}\n  frame={frame[:24]!r}\n  v{v} id={ident} quant={q!r} embedKind={kind} rows/cols={struct.unpack_from('<ii',b,o+1)}")
