import sys,re,collections
# usage: count.py file.s start_hex end_hex  (inclusive start, exclusive end)
f,s,e=sys.argv[1],int(sys.argv[2],16),int(sys.argv[3],16)
c=collections.Counter(); n=0; lw=collections.Counter(); nbytes=0
lines=[l for l in open(f) if re.match(r'\s*[0-9a-f]+:',l)]
for i,l in enumerate(lines):
    m=re.match(r'\s*([0-9a-f]+):\s+([0-9a-f]+)\s+(\S+)\s*(.*)',l)
    if not m: continue
    a=int(m.group(1),16)
    if a<s or a>=e: continue
    op=m.group(3); n+=1; c[op]+=1; nbytes+=len(m.group(2))//2
    if 'load' in op:
        parts=[p.strip() for p in m.group(4).split(',')]
        lw[(op,parts[1] if op=='device_load' else parts[0],parts[2] if op=='device_load' else parts[1])]+=1
print(f"{f} [{s:#x},{e:#x}) insns={n} bytes={nbytes}")
for k,v in c.most_common(): print(f"  {k:18s}{v}")
for k,v in lw.most_common(): print("  load",k,v)
