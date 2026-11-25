import re,sys,statistics as st,collections
lines=open(sys.argv[1]).read().splitlines()
recs=[]
for i,l in enumerate(lines):
    if l.startswith('mark '):
        kv=dict(x.split('=') for x in l.split()[2:])
        kv['exp']=l.split()[1]
        # profile pos line follows
        for j in range(i+1,min(i+4,len(lines))):
            m=re.search(r'wall_ms=([\d.]+) submit_wait_ms=([\d.]+).*submissions=(\d+).*device_ms=([\d.]+)',lines[j])
            if m: kv.update(wall=float(m[1]),sw=float(m[2]),subs=int(m[3]),dev=float(m[4]));break
        recs.append(kv)
med=lambda v: st.median(v) if v else float('nan')
print("E1 barrier cost (median over blocks>=1, 64 dispatches/submission, firmware time)")
print(f"{'op':16}{'dep us/disp':>12}{'indep us/disp':>14}{'barrier us':>11}{'dep wall us/disp':>17}")
ops=[]
for r in recs:
    if r['exp']=='E1' and r['op'] not in ops: ops.append(r['op'])
for op in ops:
    d=[r['dev'] for r in recs if r['exp']=='E1' and r['op']==op and r['dep']=='1' and int(r['block'])>0]
    n=[r['dev'] for r in recs if r['exp']=='E1' and r['op']==op and r['dep']=='0' and int(r['block'])>0]
    w=[r['wall'] for r in recs if r['exp']=='E1' and r['op']==op and r['dep']=='1' and int(r['block'])>0]
    D=med(d)*1000/64;N=med(n)*1000/64
    print(f"{op:16}{D:12.2f}{N:14.2f}{(med(d)-med(n))*1000/63:11.2f}{med(w)*1000/64:17.2f}")
print("\nE2 sync round trip (median over blocks; 100 iterations)")
print(f"{'op':10}{'K':>4}{'sync wall us/it':>16}{'sync dev us/it':>15}{'nosync wall us/it':>18}{'nosync dev us/it':>17}{'idle gap us/sync':>17}{'extra wall us/sync':>19}")
for op in ['copy32','q8_4096x1024']:
    for K in ['1','10','25','50']:
        g=lambda s,f:[r[f] for r in recs if r['exp']=='E2' and r['op']==op and r['K']==K and r['sync']==s]
        sw,sd,nw,nd=med(g('1','wall'))*10,med(g('1','dev'))*10,med(g('0','wall'))*10,med(g('0','dev'))*10
        print(f"{op:10}{K:>4}{sw:16.1f}{sd:15.1f}{nw:18.1f}{nd:17.1f}{sw-sd:17.1f}{sw-nw:19.1f}")
print("\nE3 single q8_4096x4096 after CPU idle (device us, wall us; median of 8x3)")
for idle in ['0','100','500','2000','5000','20000']:
    v=[r for r in recs if r['exp']=='E3' and r['idle_us']==idle]
    print(f"idle={idle:>6}us dev={med([r['dev'] for r in v])*1000:8.1f} wall={med([r['wall'] for r in v])*1000:8.1f} min_dev={min(r['dev'] for r in v)*1000:7.1f} max_dev={max(r['dev'] for r in v)*1000:7.1f}")
