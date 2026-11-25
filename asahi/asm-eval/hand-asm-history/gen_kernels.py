#!/usr/bin/env python3
"""Build a variant graph_kernels.h in which the mma_f32/iq2/q2/f16_scaled slots
are replaced by hand-assembled latency micro-kernels.  mma_q8/mma_f16 are kept
so the shipped hand-assembled MMA tiles can be timed too.

Kernels (one thread streams ITER float4 values, coalesced, stride T*16 bytes):
  serial : load -> wait -> 4 fadd   (one load in flight per thread; the pattern
           of build_kernels.py / tools/asahi_smoke and of compiled fp_small)
  batch8 : 8 loads on one scoreboard slot, one wait, 32 fadd
  pingpong: 8 loads on slot 0 and 8 on slot 1 alternately (software pipelined,
           what Mesa's block-local agx_insert_waits never produces across
           loop iterations)
Args: p[0]=out, p[1]=src, n[0]=T (total threads)."""
import re, struct, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools/asahi_smoke/vendor'))
from assemble import assemble_multiline

ITER = 128

def prologue():
    return ['get_sr r0, sr80',
            'device_load 0, i32, xy, r2_r3, u0_u1, 0, unsigned',
            'device_load 0, i32, xy, r4_r5, u0_u1, 2, unsigned',
            'device_load 0, i32, x, r6, u0_u1, 40, unsigned', 'wait 0',
            'imadd r7, r6, 4, 0',          # stride in i32 units = 4*T
            'imadd r9, r0, 4, 0',          # first index
            'mov_imm r8, 0, 0', 'mov_imm r1, 0, 0']

def epilogue():
    return ['fadd32 r8, r8, r1',
            'device_store 0, i32, x, r8, r2_r3, r0, unsigned, lsl 0, 0',
            'wait 0', 'stop']

def serial():
    s = prologue()
    for _ in range(ITER):
        s += ['device_load 0, i32, xyzw, r10_r11_r12_r13, r4_r5, r9, unsigned',
              'iadd r9, r9, r7', 'wait 0']
        s += [f'fadd32 r8, r8, r{10+k}' for k in range(4)]
    return s + epilogue()

def batch(depth, slots):
    s = prologue()
    groups = ITER // depth
    def issue(g):
        slot = g % slots
        base = 10 + (g % slots) * depth * 4
        out = []
        for d in range(depth):
            r = base + d * 4
            out += [f'device_load {slot}, i32, xyzw, r{r}_r{r+1}_r{r+2}_r{r+3}, r4_r5, r9, unsigned',
                    'iadd r9, r9, r7']
        return out
    def consume(g):
        base = 10 + (g % slots) * depth * 4
        acc = 'r8' if g % 2 == 0 else 'r1'
        return [f'fadd32 {acc}, {acc}, r{base+k}' for k in range(depth * 4)]
    if slots == 1:
        for g in range(groups):
            s += issue(g) + ['wait 0'] + consume(g)
    else:
        s += issue(0)
        for g in range(groups):
            if g + 1 < groups:
                s += issue(g + 1)
            s += [f'wait {g % 2}'] + consume(g)
    return s + epilogue()

def blob(lines):
    b = bytes(assemble_multiline(lines))
    return b + bytes((-len(b)) % 4)

if __name__ == '__main__':
    kernels = {  # slot -> (asm, halfregs)
        'mma_f32': (serial(), 104),
        'mma_iq2': (batch(8, 1), 104),
        'mma_q2': (batch(8, 2), 156),       # r10..r73 -> 148 halfregs
        'mma_f16_scaled': (serial(), 256),  # low occupancy (384 thr/core)
    }
    # low-occupancy batched variant replaces nothing; built in a second header
    src = (ROOT / 'asahi/graph_kernels.h').read_text()
    order = ['mma_q8', 'mma_f16', 'mma_f32', 'mma_iq2', 'mma_q2', 'mma_f16_scaled']
    ent = {}
    for name in order:
        m = re.search(r'\{graph_' + name + r',(\d+),(\d+),(.*?)\}', src)
        ent[name] = [int(x) for x in [m.group(1), m.group(2)] + m.group(3).split(',')]
    off = ent['mma_f32'][1]
    for name in order[2:]:
        lines, regs = kernels[name]
        b = blob(lines)
        words = struct.unpack('<' + 'I' * (len(b) // 4), b)
        src = re.sub(r'static const uint32_t graph_' + name + r'\[\] = \{.*?\};',
                     'static const uint32_t graph_' + name + '[] = {' + ','.join(hex(w) for w in words) + '};', src, flags=re.S)
        e = ent[name]
        new = [len(b), off, 0, regs, 0, 128] + e[6:]
        src = re.sub(r'\{graph_' + name + r',[0-9,]*\}', '{graph_' + name + ',' + ','.join(map(str, new)) + '}', src)
        print(name, len(lines), 'insns', len(b), 'bytes', 'regs', regs, 'offset', off)
        off = (off + len(b) + 127) & ~127
    assert off < 4 * 1024 * 1024
    out = Path(__file__).resolve().parent / 'variant/asahi/graph_kernels.h'
    out.write_text(src)
    (Path(__file__).resolve().parent / 'serial.s').write_text('\n'.join(serial()) + '\n')
    (Path(__file__).resolve().parent / 'pingpong.s').write_text('\n'.join(batch(8, 2)) + '\n')
