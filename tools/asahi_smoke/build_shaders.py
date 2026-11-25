#!/usr/bin/env python3
"""Generate correctness-first G13 assembly, one 32-element partial dot/thread.

These intentionally simple kernels are smoke tests, not tuned ds4 kernels.
Quant layouts follow ds4.c q2_k_value_f32/ds4_vec_dot_iq2_xxs_f32.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'vendor'))
from assemble import assemble_multiline


def kernel(kind):
    stride, mask = (84, 63) if kind == 'q2' else (66, 127)
    a = [
        'get_sr r0, sr80', 'asr r1, r0, 3', 'and r2, r0, 7',
        f'imadd r3, r1, {stride}, 0', 'mov r4, u0', 'mov r5, u1',
        'iadd r4_r5, r4_r5, r3', f'and r6, r0, {mask}',
        'imadd r6, r6, 32, 0', 'mov r7, 0',
    ]
    if kind == 'q2':
        a += ['device_load 0, i16, x, r8l, r4_r5, 40, unsigned',
              'device_load 0, i16, x, r9l, r4_r5, 41, unsigned', 'wait 0',
              'fadd32 r8, r8l, 0.0', 'fadd32 r9, r9l, 0.0',
              'asr r12, r2, 2', 'imadd r12, r12, 32, 16',
              'imadd r14, r2, 2, 0', 'and r15, r2, 3',
              'imadd r15, r15, 2, 0']
        for j in range(32):
            if j % 16 == 0:
                a += ['device_load 0, i8, x, r13, r4_r5, r14, unsigned', 'wait 0',
                      'and r10, r13, 15', 'asr r11, r13, 4',
                      # Match Mesa's integer-to-float RTE mode: RTZ produced
                      # zeros on the tested G13C, despite assembling cleanly.
                      'convert u32_to_f, r10, r10, rte',
                      'convert u32_to_f, r11, r11, rte',
                      'fmul32 r10, r10, r8', 'fmul32 r11, r11, r9',
                      'iadd r14, r14, 1']
            a += ['device_load 0, i8, x, r16, r4_r5, r12, unsigned',
                  'device_load 0, i32, x, r17, u4_u5, r6, unsigned', 'wait 0',
                  'asr r16, r16, r15', 'and r16, r16, 3',
                  'convert u32_to_f, r16, r16, rte',
                  'fmul32 r18, r16, r10', 'fadd32 r18, r18, r11.neg',
                  'fmadd32 r7, r18, r17, r7',
                  'iadd r12, r12, 1', 'iadd r6, r6, 1']
    else:
        a += ['device_load 0, i16, x, r8l, r4_r5, 0, unsigned',
              'imadd r11, r2, 4, 3',
              'device_load 0, i16, x, r9, r4_r5, r11, unsigned',
              'iadd r11, r11, 1',
              'device_load 0, i16, x, r19, r4_r5, r11, unsigned', 'wait 0',
              'bfi r9, r9, r19, 16, mask 0xffff',
              'fadd32 r8, r8l, 0.0', 'fmul32 r8, r8, 0.125',
              'bfeil r10, 0, r9, 28, mask 0xf', 'imadd r10, r10, 2, 1',
              'convert u32_to_f, r10, r10, rte', 'fmul32 r10, r10, r8',
              'imadd r11, r2, 8, 2']
        for group in range(4):
            a += ['device_load 0, i8, x, r12, r4_r5, r11, unsigned',
                  f'bfeil r13, 0, r9, {group*7}, mask 0x7f',
                  'device_load 0, i8, x, r13, u8_u9, r13, unsigned', 'wait 0',
                  'imadd r12, r12, 8, 0']
            for j in range(8):
                a += ['device_load 0, i8, x, r15, u6_u7, r12, unsigned',
                      'device_load 0, i32, x, r17, u4_u5, r6, unsigned', 'wait 0',
                      f'bfeil r14, 0, r13, {j}, mask 1',
                      'isub r14, 1, r14, lsl 1',
                      'convert s32_to_f, r14, r14, rte',
                      'convert u32_to_f, r15, r15, rte',
                      'fmul32 r16, r15, r14', 'fmul32 r16, r16, r10',
                      'fmadd32 r7, r16, r17, r7',
                      'iadd r12, r12, 1', 'iadd r6, r6, 1']
            a += ['iadd r11, r11, 1']
    a += ['device_store 0, i32, x, r7, u2_u3, r0, unsigned, lsl 0, 0',
          'wait 0', 'stop']
    return a


def build():
    for kind in ['q2', 'iq2']:
        source = kernel(kind)
        (ROOT / f'{kind}.s').write_text('\n'.join(source) + '\n')
        binary = assemble_multiline(source)
        (ROOT / f'{kind}.bin').write_bytes(binary)
        print(kind, len(source), 'instructions', len(binary), 'bytes')
        n = 128 if kind == 'iq2' else 64
        reduce = ['get_sr r0, sr80', f'imadd r1, r0, {n}, 0', 'mov r7, 0']
        for _ in range(n):
            reduce += ['device_load 0, i32, x, r8, u2_u3, r1, unsigned',
                       'wait 0', 'fadd32 r7, r7, r8', 'iadd r1, r1, 1']
        reduce += ['device_store 0, i32, x, r7, u10_u11, r0, unsigned, lsl 0, 0',
                   'wait 0', 'stop']
        (ROOT / f'{kind}_reduce.bin').write_bytes(assemble_multiline(reduce))
        (ROOT / f'{kind}_reduce.s').write_text('\n'.join(reduce)+'\n')

    chain = ['get_sr r0, sr80',
             'device_load 0, i32, x, r1, u2_u3, r0, unsigned', 'wait 0',
             'iadd r1, r1, 1',
             'device_store 0, i32, x, r1, u2_u3, r0, unsigned, lsl 0, 0',
             'wait 0', 'stop']
    (ROOT / 'chain.bin').write_bytes(assemble_multiline(chain))
    (ROOT / 'chain.s').write_text('\n'.join(chain)+'\n')


if __name__ == '__main__':
    build()
