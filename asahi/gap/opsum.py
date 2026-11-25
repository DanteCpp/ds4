import re,collections,sys
lines=open(sys.argv[1]).read().splitlines()
blocks=[];cur=None
for l in lines:
    if 'profile pos=' in l: cur=[l,[]];blocks.append(cur)
    elif 'profile op=' in l and cur: cur[1].append(l)
dec=blocks[-int(sys.argv[2]) if len(sys.argv)>2 else -7:]
agg=collections.defaultdict(lambda:[0,0.0]);dev=0
for head,ops in dec:
    dev+=float(re.search(r'device_ms=([\d.]+)',head).group(1))
    for o in ops:
        m=re.search(r'op=(\S+) calls=(\d+) submit_wait_ms=([\d.]+) device_ms=([\d.]+)',o)
        agg[m.group(1)][0]+=int(m.group(2)); agg[m.group(1)][1]+=float(m.group(4))
n=len(dec)
print("tokens",n,"device ms/token %.1f"%(dev/n))
for k,v in sorted(agg.items(),key=lambda x:-x[1][1]):
    if v[1]/n>0.5: print(f"{k:16s} calls/tok={v[0]/n:6.1f} ms/tok={v[1]/n:7.2f} us/call={1000*v[1]/max(v[0],1):8.1f}")
