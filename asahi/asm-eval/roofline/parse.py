import re, sys, statistics as st
rows = {}
cur = None
for line in open(sys.argv[1]):
    m = re.match(r"rl op=(\S+) mode=(\S+) block=(\d+) reps=(\d+) bytes=(\d+) sets=(\d+)", line)
    if m: cur = m.groups(); continue
    m = re.search(r"op=batch calls=\d+ submit_wait_ms=([\d.]+) device_ms=([\d.]+)", line)
    if m and cur:
        op, mode, blk, reps, by, sets = cur
        if int(blk) > 0:
            rows.setdefault((op, mode, int(reps), int(by), int(sets)), []).append((float(m.group(2)), float(m.group(1))))
        cur = None
print("%-24s %-7s %5s %9s %10s %10s %9s" % ("op", "mode", "sets", "MB/call", "dev_us", "wall_us", "GB/s"))
for (op, mode, reps, by, sets), v in rows.items():
    d = st.median(x[0] for x in v) * 1000 / reps
    w = st.median(x[1] for x in v) * 1000 / reps
    gb = by * (2 if op.startswith("copy") else 1) / (d * 1e-6) / 1e9 if d > 0 else 0
    print("%-24s %-7s %5d %9.2f %10.2f %10.2f %9.1f" % (op, mode, sets, by / 1e6, d, w, gb))
