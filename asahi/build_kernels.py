#!/usr/bin/env python3
"""Build native G13 matrix-vector kernels offline; no runtime compiler/API."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'tools/asahi_smoke'))
from build_shaders import kernel
from assemble import assemble_multiline

def q8():
    a = ['get_sr r0, sr80', 'imadd r3, r0, 34, 0',
         'mov r4, u0', 'mov r5, u1', 'iadd r4_r5, r4_r5, r3',
         'and r6, r0, u12', 'imadd r6, r6, 32, 0', 'mov r7, 0',
         'device_load 0, i16, x, r8l, r4_r5, 0, unsigned', 'wait 0',
         'fadd32 r8, r8l, 0.0']
    for j in range(32):
        a += [f'device_load 0, i8, x, r15, r4_r5, {2+j}, unsigned',
              'device_load 0, i32, x, r17, u4_u5, r6, unsigned', 'wait 0',
              'convert s8_to_f, r15, r15, rte', 'fmul32 r15, r15, r8',
              'fmadd32 r7, r15, r17, r7', 'iadd r6, r6, 1']
    return a + ['device_store 0, i32, x, r7, u2_u3, r0, unsigned, lsl 0, 0',
                'wait 0', 'stop']

def reduce(n):
    # n may exceed the instruction's 8-bit immediate field.
    a = ['get_sr r0, sr80', 'iadd r9, u12, 1',
         'imadd r1, r0, r9, 0', 'mov r7, 0']
    for _ in range(n):
        a += ['device_load 0, i32, x, r8, u2_u3, r1, unsigned',
              'wait 0', 'fadd32 r7, r7, r8', 'iadd r1, r1, 1']
    return a + ['device_store 0, i32, x, r7, u10_u11, r0, unsigned, lsl 0, 0',
                'wait 0', 'stop']

def quantized(kind):
    # Exact integer dot products represented in FP32. These bounded sums fit
    # in the 24-bit mantissa; apply activation scales only during reduction.
    if kind == 'q8':
        a = ['get_sr r0, sr80', 'imadd r3, r0, 34, 0',
             'mov r4, u0', 'mov r5, u1', 'iadd r4_r5, r4_r5, r3',
             'and r6, r0, u12', 'imadd r6, r6, 32, 0']
        a += [f'mov r{20+i}, 0' for i in range(4)]
        for j in range(32):
            acc = 20+(j//4)%4
            a += [f'device_load 0, i8, x, r15, r4_r5, {j+2}, unsigned',
                  'device_load 0, i32, x, r17, u4_u5, r6, unsigned', 'wait 0',
                  'convert s8_to_f, r15, r15, rte',
                  f'fmadd32 r{acc}, r15, r17, r{acc}', 'iadd r6, r6, 1']
        a += ['imadd r1, r0, 4, 0']
        for i in range(4):
            a += [f'device_store 0, i32, x, r{20+i}, u2_u3, r1, unsigned, lsl 0, 0', 'iadd r1, r1, 1']
        return a+['wait 0', 'stop']
    a = [s.replace('and r6, r0, 127', 'and r6, r0, u12').replace(
             'and r6, r0, 63', 'and r6, r0, u12') for s in kernel(kind)][:-3]
    if kind == 'iq2':
        a = [s.replace('fmul32 r10, r10, r8', 'fmul32 r10, r10, 0.5')
             for s in a if s != 'fmul32 r16, r16, r10']
        a += ['fmul32 r7, r7, r10',
              'device_store 0, i32, x, r7, u2_u3, r0, unsigned, lsl 0, 0']
    else:
        b = ['mov r20, 0']
        for s in a:
            if s in ('fmul32 r10, r10, r8', 'fmul32 r11, r11, r9', 'fadd32 r18, r18, r11.neg'):
                continue
            b.append(s)
            if s == 'fmadd32 r7, r18, r17, r7':
                b.append('fmadd32 r20, r11, r17, r20')
        a = b+['imadd r1, r0, 2, 0',
               'device_store 0, i32, x, r7, u2_u3, r1, unsigned, lsl 0, 0',
               'iadd r1, r1, 1',
               'device_store 0, i32, x, r20, u2_u3, r1, unsigned, lsl 0, 0']
    return a+['wait 0', 'stop']

def quant_reduce(kind, cols):
    n = cols//(32 if kind == 'q8' else 256)
    stride = {'q8':34,'q2':84,'iq2':66}[kind]
    parts = {'q8':4,'q2':16,'iq2':8}[kind]
    a = ['get_sr r0, sr80', 'iadd r2, u12, 1',
         f'asr r2, r2, {0 if kind == "q8" else 3}', 'imadd r3, r0, r2, 0',
         f'imadd r1, r3, {parts}, 0', f'imadd r3, r3, {stride}, 0',
         'mov r4, u0', 'mov r5, u1', 'iadd r4_r5, r4_r5, r3',
         'mov r2, 0', 'mov r7, 0']
    if kind == 'q8':
        a += [f'mov r{i}, 0' for i in range(20,28)]
    for b in range(n):
        a += ['device_load 0, i32, x, r8, u14_u15, r2, unsigned']
        off = 40 if kind == 'q2' else 0
        a += [f'device_load 0, i16, x, r9l, r4_r5, {off}, unsigned']
        if kind == 'q2':
            a += ['device_load 0, i16, x, r10l, r4_r5, 41, unsigned']
        a += ['wait 0', 'fadd32 r9, r9l, 0.0']
        if kind != 'q2':
            a += ['fmul32 r9, r9, r8']
        if kind == 'q2':
            a += ['fadd32 r10, r10l, 0.0']
        if kind == 'q8':
            for j in range(4):
                a += [f'device_load 0, i32, x, r{16+j}, u2_u3, r1, unsigned', 'iadd r1, r1, 1']
            a += ['wait 0']
            for j in range(4):
                acc=20+(b%2)*4+j
                a += [f'fmadd32 r{acc}, r{16+j}, r9, r{acc}']
        else:
            a += ['mov r16, 0', 'mov r17, 0']
            for j in range(parts):
                a += ['device_load 0, i32, x, r18, u2_u3, r1, unsigned', 'wait 0',
                      f'fadd32 r{16+j%2}, r{16+j%2}, r18', 'iadd r1, r1, 1']
            if kind == 'q2':
                # GCC's AArch64 reference factors the activation scale out:
                # sum = fma(xscale, fma(-dmin, minsum, d*isum), sum).
                # Applying xscale to d/dmin first changes rounding at every
                # block and can change later activation quantization bins.
                a += ['fmul32 r16, r16, r9',
                      'fmadd32 r16, r17, r10.neg, r16',
                      'fmadd32 r7, r16, r8, r7']
            else:
                a += ['fadd32 r16, r16, r17', 'fmadd32 r7, r16, r9, r7']
        a += [f'iadd r4_r5, r4_r5, {stride}', 'iadd r2, r2, 1']
    if kind == 'q8':
        a += [f'fadd32 r{20+j}, r{20+j}, r{24+j}' for j in range(4)]
        a += ['fadd32 r20, r20, r21', 'fadd32 r22, r22, r23', 'fadd32 r7, r20, r22']
    elif kind == 'iq2':
        a += ['fmul32 r7, r7, 0.25']
    return a+['device_store 0, i32, x, r7, u10_u11, r0, unsigned, lsl 0, 0', 'wait 0', 'stop']

sources = {'q8': q8()}
for kind, mask in [('q2', 63), ('iq2', 127)]:
    sources[kind] = [line.replace(f'and r6, r0, {mask}', 'and r6, r0, u12')
                     for line in kernel(kind)]
for bits in range(5, 16):
    sources[f'reduce_{bits}'] = reduce((1 << bits) // 32)
for kind in ['q8','q2','iq2']:
    sources[f'{kind}_quant'] = quantized(kind)
for kind in ['q8','q2','iq2']:
    for bits in range(5 if kind == 'q8' else 8, 16):
        sources[f'{kind}_quant_reduce_{bits}'] = quant_reduce(kind, 1 << bits)
out = ['/* Generated by asahi/build_kernels.py. */', '#ifndef DS4_ASAHI_KERNELS_H',
       '#define DS4_ASAHI_KERNELS_H']
for name, source in sources.items():
    binary = assemble_multiline(source)
    assert len(binary) < 262144, (name, len(binary))
    out.append(f'static const unsigned char asahi_{name}[] = {{')
    for i in range(0, len(binary), 20):
        out.append('    ' + ','.join(f'0x{b:02x}' for b in binary[i:i+20]) + ',')
    out.append('};')
out += ['struct asahi_blob { const unsigned char *data; unsigned bytes; };',
        'static const struct asahi_blob asahi_kernels[] = {']
for name in sources:
    out.append(f'    {{asahi_{name}, sizeof(asahi_{name})}},')
out += ['};', '#endif', '']
(ROOT / 'kernels.h').write_text('\n'.join(out))
print(f'Built {len(sources)} native Asahi kernels')
