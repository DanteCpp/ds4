#!/usr/bin/env python3
"""Alternate pinned/aurora microbenchmarks and report median device time.

Usage: run_ab.py [runs]   (run from anywhere; logs go to results/)
Per run: median over blocks 1..8 of batch device_ms / 64.  Final: median of
per-run medians, plus min/max.  Run order alternates ABAB.. then BABA.. so
thermal drift is not attributed to one variant.
"""
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RES = HERE / "results"
RES.mkdir(exist_ok=True)
runs = int(sys.argv[1]) if len(sys.argv) > 1 else 5
BENCHES = {
    "bench-compressor": re.compile(r"compressor block=(\d+) quad=(\d)"),
    "hot-kernel-bench": re.compile(r"hot op=(\S+) block=(\d+)"),
}
DEV = re.compile(r"op=batch calls=1 .*device_ms=([0-9.]+)")


def parse(bench, text):
    out = defaultdict(list)
    key = None
    for line in text.splitlines():
        m = BENCHES[bench].search(line)
        if m:
            if bench == "bench-compressor":
                block, label = int(m.group(1)), ("quad(1024+256)" if m.group(2) == "1" else "pair512")
            else:
                label, block = m.group(1), int(m.group(2))
            key = (label, block)
            continue
        d = DEV.search(line)
        if d and key:
            if key[1] > 0:  # discard warm-up block 0
                out[key[0]].append(float(d.group(1)) * 1000 / 64)  # us per repetition
            key = None
    return {k: statistics.median(v) for k, v in out.items()}


results = defaultdict(lambda: defaultdict(list))
checks = defaultdict(set)
order = []
for r in range(runs):
    pair = ["pinned", "aurora"] if r % 2 == 0 else ["aurora", "pinned"]
    order += pair
for i, v in enumerate(order):
    for bench in BENCHES:
        exe = HERE / "variants" / v / bench
        p = subprocess.run([str(exe)], cwd=ROOT, capture_output=True, text=True, timeout=600)
        log = RES / f"{bench}-{v}-{i:02d}.log"
        log.write_text(p.stdout + p.stderr)
        if p.returncode:
            print(f"FAIL {bench} {v} rc={p.returncode}, see {log}")
            continue
        for k, val in parse(bench, p.stdout + p.stderr).items():
            results[(bench, k)][v].append(val)
        m = re.search(r"checksum .*", p.stderr)
        if m:
            checks[(bench, v)].add(m.group(0))
        print(f"run {i:2d} {v:6s} {bench} ok", flush=True)

lines = ["| bench | shape/op | pinned 26.2.5 median us (min-max) | aurora median us (min-max) | aurora/pinned |",
         "|---|---|---:|---:|---:|"]
for (bench, k), d in sorted(results.items()):
    a, b = d["pinned"], d["aurora"]
    ma, mb = statistics.median(a), statistics.median(b)
    lines.append(f"| {bench} | {k} | {ma:.2f} ({min(a):.2f}-{max(a):.2f}) n={len(a)} | "
                 f"{mb:.2f} ({min(b):.2f}-{max(b):.2f}) n={len(b)} | {mb/ma:.3f} |")
summary = "\n".join(lines)
print(summary)
for (bench, v), c in sorted(checks.items()):
    print(f"checksum {bench} {v}: {sorted(c)}")
(RES / "ab-summary.md").write_text(summary + "\n\n" + "\n".join(
    f"checksum {bench} {v}: {sorted(c)}" for (bench, v), c in sorted(checks.items())) + "\n")
