import re,sys,statistics as st
def load(path):
    rows=[]
    for line in open(path,errors='replace'):
        if 'asahi profile pos=' not in line: continue
        d=dict(re.findall(r'(\w+)=([-\d.]+)',line))
        rows.append({k:float(v) for k,v in d.items()})
    return rows
for path in sys.argv[1:]:
    rows=load(path)
    # keep last occurrence block: decode positions >=16 (or >=5 for warm runs)
    first=int(rows[0]['pos']) if rows else 0
    print('==',path,'n=',len(rows))
    mx=max(r['pos'] for r in rows)
    start=16 if mx>100 else 5
    # take last len rows with pos>=start (measurement pass is last)
    dec=[r for r in rows if r['pos']>=start]
    if mx<=20: dec=dec[-12:]
    n=len(dec)
    def m(k): return sum(r.get(k,0) for r in dec)/n
    for k in ['wall_ms','submit_wait_ms','cache_ms','read_completion_ms','other_ms','device_ms','read_MiB','misses','submissions','read_submits','moe_splits','early_experts']:
        print(f'  {k:20s} mean={m(k):9.3f}')
    z=[r for r in dec if r['read_MiB']==0]
    print('  zero-read tokens',len(z))
    # effective delivered bandwidth while exposed: MiB / (read_completion)
    tot_mib=sum(r['read_MiB'] for r in dec); tot_rc=sum(r['read_completion_ms'] for r in dec); tot_wall=sum(r['wall_ms'] for r in dec)
    print(f'  MiB/s over exposed wait = {tot_mib/(tot_rc/1000):.0f}; MiB/s over wall = {tot_mib/(tot_wall/1000):.0f}')
    # linear fit wall ~ a + b*MiB ; read_completion ~ a + b*MiB
    xs=[r['read_MiB'] for r in dec]
    for k in ['wall_ms','read_completion_ms','device_ms','submit_wait_ms']:
        ys=[r[k] for r in dec]
        mx_=st.mean(xs); my=st.mean(ys)
        sxx=sum((x-mx_)**2 for x in xs); sxy=sum((x-mx_)*(y-my) for x,y in zip(xs,ys))
        b=sxy/sxx if sxx else 0; a=my-b*mx_
        r=sxy/ (sxx*sum((y-my)**2 for y in ys))**0.5 if sxx else 0
        print(f'  fit {k:18s} = {a:7.1f} + {b:.4f}*MiB  (r={r:.2f}) -> ms per GiB {b*1024:.0f}')
    # wall minus read completion = non-I/O wall
    print('  wall - read_completion mean', m('wall_ms')-m('read_completion_ms'))
    qs=sorted(xs); print('  read_MiB p10/p50/p90', qs[n//10],qs[n//2],qs[9*n//10])
    qs=sorted(r['misses'] for r in dec); print('  misses p10/p50/p90', qs[n//10],qs[n//2],qs[9*n//10])
