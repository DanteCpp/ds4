import struct, sys, re, collections
# minimal GGUF v3 tensor-info reader; computes per-tensor bytes and per-token touched bytes
TS = {0:(1,4),1:(1,2),8:(32,34),10:(256,84),16:(256,66),30:(1,2),2:(32,18),3:(32,20),12:(256,144),14:(256,210),13:(256,176),11:(256,110),24:(1,1),26:(1,4),28:(1,8),39:(32,17)}
f=open(sys.argv[1],'rb')
def r(fmt): return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]
def rs(): n=r('Q'); return f.read(n).decode('utf-8','replace')
def rv(t):
    if t in (0,1): return r('B' if t==0 else 'b')
    if t in (2,3): return r('H' if t==2 else 'h')
    if t in (4,5): return r('I' if t==4 else 'i')
    if t==6: return r('f')
    if t==7: return r('B')
    if t==8: return rs()
    if t==9:
        et=r('I'); n=r('Q'); return [rv(et) for _ in range(n)] if n<64 else [rv(et) for _ in range(n)] and None
    if t in (10,11): return r('Q' if t==10 else 'q')
    if t==12: return r('d')
    raise Exception(t)
assert f.read(4)==b'GGUF'; ver=r('I'); nt=r('Q'); nkv=r('Q')
for _ in range(nkv):
    k=rs(); t=r('I'); v=rv(t)
tens=[]
for _ in range(nt):
    name=rs(); nd=r('I'); dims=[r('Q') for _ in range(nd)]; typ=r('I'); off=r('Q')
    tens.append((name,dims,typ,off))
tens.sort(key=lambda x:x[3])
sizes={}
for i,(n,d,t,o) in enumerate(tens):
    if i+1<len(tens): sizes[n]=tens[i+1][3]-o
    else: sizes[n]=None
cat=collections.Counter(); types={}
for n,d,t,o in tens:
    s=sizes[n]
    if s is None:
        ne=1
        for x in d: ne*=x
        bs,bb=TS.get(t,(1,4)); s=ne//bs*bb
    key=re.sub(r'blk\.\d+\.','blk.N.',n)
    cat[key]+=s; types[key]=(t,d)
tot=sum(cat.values())
for k,v in sorted(cat.items(), key=lambda x:-x[1]):
    print(f"{v/2**20:12.1f} MiB  type={types[k][0]:3d} dims={types[k][1]}  {k}")
print("total GiB", tot/2**30)
