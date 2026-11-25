#!/usr/bin/env python3
"""Per-kernel static comparison of two build_graph_eval.py outputs.

Usage: compare.py <dirA> <dirB> [--csv out.csv] [--disasm-dir DIR]
Disassembles preamble and main shader with the applegpu disassembler vendored
in ds4 (tools/asahi_smoke/vendor) and counts instructions by class.
"""
import argparse
import collections
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "tools/asahi_smoke/vendor"))
import applegpu  # noqa: E402

CLASSES = {
    "load": ("device_load", "stack_load", "uniform_load", "local_load", "threadgroup_load"),
    "store": ("device_store", "stack_store", "uniform_store", "local_store", "threadgroup_store"),
    "wait": ("wait",),
    "branch": ("jmp_", "jmp", "pop_exec", "if_", "else_", "while_", "break", "call", "ret"),
    "simd": ("quad_", "simd_"),
    "barrier": ("threadgroup_barrier", "barrier", "memory_barrier"),
    "fma": ("fmadd", "ffma", "fmul", "fadd", "hfma", "hmul", "hadd"),
    "stack": ("stack_",),
}


def disasm(code, start):
    """Yield (pc, mnem, length, text) until stop."""
    p = start
    while p < len(code):
        n = applegpu.opcode_to_number(code[p:])
        for o in applegpu.instruction_descriptors:
            if o.matches(n):
                mnem = o.decode_mnem(n)
                length = o.decode_size(n)
                try:
                    txt = str(o.disassemble(n, pc=p))
                except Exception as e:  # pragma: no cover
                    txt = f"{mnem} <{e}>"
                yield p, mnem, length, txt
                if mnem == "stop":
                    return
                break
        else:
            yield p, "<fail>", 2, "<disassembly failed>"
            length = 2
        p += length


def analyse(d, name, s, dump):
    code = (d / "bin" / f"{name}.bin").read_bytes()
    out = {}
    for part, start in (("main", s["main_offset"]),
                        ("pre", s["preamble_offset"] if s["preamble_regs"] else None)):
        if start is None:
            out[part] = None
            continue
        insns = list(disasm(code, start))
        c = collections.Counter()
        for _, m, ln, _ in insns:
            c["n"] += 1
            c["bytes"] += ln
            if m == "<fail>":
                c["fail"] += 1
            for k, prefixes in CLASSES.items():
                if any(m == p or m.startswith(p) for p in prefixes):
                    c[k] += 1
        out[part] = dict(c)
        if dump:
            with open(dump / f"{name}.{part}.s", "w") as f:
                for pc, _, ln, txt in insns:
                    f.write(f"{pc:5x}: {code[pc:pc+ln].hex():20s} {txt}\n")
    return out


ap = argparse.ArgumentParser()
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--csv")
ap.add_argument("--disasm", action="store_true")
args = ap.parse_args()
A, B = Path(args.a), Path(args.b)
sa = json.loads((A / "stats.json").read_text())
sb = json.loads((B / "stats.json").read_text())
rows = []
for name in sorted(set(sa) | set(sb)):
    if name not in sa or name not in sb:
        print("only in one side:", name)
        continue
    da = db = None
    if args.disasm:
        (A / "disasm").mkdir(exist_ok=True)
        (B / "disasm").mkdir(exist_ok=True)
        da, db = A / "disasm", B / "disasm"
    ia = analyse(A, name, sa[name], da)
    ib = analyse(B, name, sb[name], db)
    ga = lambda i, part, k: (i[part] or {}).get(k, 0)
    rows.append(dict(
        kernel=name,
        bin_a=sa[name]["binary_size"], bin_b=sb[name]["binary_size"],
        main_bytes_a=ga(ia, "main", "bytes"), main_bytes_b=ga(ib, "main", "bytes"),
        main_insn_a=ga(ia, "main", "n"), main_insn_b=ga(ib, "main", "n"),
        pre_insn_a=ga(ia, "pre", "n"), pre_insn_b=ga(ib, "pre", "n"),
        regs_a=sa[name]["regs"], regs_b=sb[name]["regs"],
        pregs_a=sa[name]["preamble_regs"], pregs_b=sb[name]["preamble_regs"],
        pushes_a=sa[name]["pushes"], pushes_b=sb[name]["pushes"],
        local_a=sa[name]["local_size"], local_b=sb[name]["local_size"],
        wg_a=sa[name]["workgroup"][0], wg_b=sb[name]["workgroup"][0],
        scratch_b=sb[name].get("scratch_size"),
        load_a=ga(ia, "main", "load"), load_b=ga(ib, "main", "load"),
        store_a=ga(ia, "main", "store"), store_b=ga(ib, "main", "store"),
        wait_a=ga(ia, "main", "wait"), wait_b=ga(ib, "main", "wait"),
        branch_a=ga(ia, "main", "branch"), branch_b=ga(ib, "main", "branch"),
        simd_a=ga(ia, "main", "simd"), simd_b=ga(ib, "main", "simd"),
        fail_a=ga(ia, "main", "fail") + ga(ia, "pre", "fail"),
        fail_b=ga(ib, "main", "fail") + ga(ib, "pre", "fail"),
        identical=int((A / "bin" / f"{name}.bin").read_bytes() == (B / "bin" / f"{name}.bin").read_bytes()),
    ))
if args.csv:
    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
hdr = f"{'kernel':34s} {'bin A/B':>13s} {'main insn A/B':>14s} {'pre A/B':>9s} {'regs A/B':>9s} {'preg':>7s} {'ld':>7s} {'wait':>7s} {'br':>7s} {'loc':>11s} same"
print(hdr)
for r in rows:
    print(f"{r['kernel']:34s} {r['bin_a']:6d}/{r['bin_b']:<6d} {r['main_insn_a']:6d}/{r['main_insn_b']:<7d}"
          f" {r['pre_insn_a']:4d}/{r['pre_insn_b']:<4d} {r['regs_a']:4d}/{r['regs_b']:<4d}"
          f" {r['pregs_a']:3d}/{r['pregs_b']:<3d} {r['load_a']:3d}/{r['load_b']:<3d}"
          f" {r['wait_a']:3d}/{r['wait_b']:<3d} {r['branch_a']:3d}/{r['branch_b']:<3d}"
          f" {r['local_a']:5d}/{r['local_b']:<5d} {r['identical']}")
tot = lambda k: sum(r[k] for r in rows)
print(f"TOTAL bin {tot('bin_a')}/{tot('bin_b')}  main insn {tot('main_insn_a')}/{tot('main_insn_b')}"
      f"  regs {tot('regs_a')}/{tot('regs_b')}  identical {tot('identical')}/{len(rows)}"
      f"  disasm-fail {tot('fail_a')}/{tot('fail_b')}")
