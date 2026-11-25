import re, sys, statistics as st
cur=None; res={}
for line in open(sys.argv[1]):
    m=re.match(r'bench name=(\S+) block=(\d+) reps=(\d+) work=(\S+) unit=(\S+)',line)
    if m: cur=(m.group(1),int(m.group(2)),int(m.group(3)),float(m.group(4)),m.group(5)); continue
    m=re.search(r'op=batch calls=1 .*device_ms=(\S+)',line)
    if m and cur:
        n,b,r,w,u=cur
        if b>0: res.setdefault(n,[]).append((float(m.group(1))/r, w, u))
        cur=None
    if 'check' in line: print(line.strip())
for n,v in res.items():
    us=st.median(x[0] for x in v)*1000; w=v[0][1]; u=v[0][2]
    rate = w/(us*1e-6)
    print(f"{n:28s} {us:10.1f} us/dispatch  " + (f"{rate/1e12:6.2f} TFLOP/s" if u=='flop' else f"{rate/1e9:7.1f} GB/s") + f"  (n={len(v)})")
