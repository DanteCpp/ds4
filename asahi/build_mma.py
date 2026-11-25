#!/usr/bin/env python3
"""Native G13 64-row x 32-token x 32-K SIMD matrix tiles.

The pinned Mesa backend does not expose simd_matrix_fmadd32. Assemble this
small kernel directly, using the same Args ABI as compiled graph kernels.
Four SIMD groups share 6 KiB of half tiles and accumulate eight float8x8
fragments each, in the order used by Metal's kernel_mul_mm.
"""
import sys
import struct
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools/asahi_smoke/vendor'))
from assemble import assemble_multiline


def matrix_kernel(kind):
    scaled = kind == 'f16_scaled'
    if scaled:kind = 'f16'
    pair = kind == 'iq2'
    mapped = kind in ('iq2', 'q2')
    W = 64
    X = 90 if pair else 64 if mapped else 80
    s = [
        'mov r0, 0', 'get_sr r15, sr80', 'get_sr r14, sr81',
        'asr r13, r15, 7', 'imadd r13, r13, 64, 0',
        'imadd r14, r14, 32, 0', 'and r15, r15, 127',
        'device_load 0, i32, xy, r2_r3, u0_u1, 0, unsigned',
        'device_load 0, i32, xy, r4_r5, u0_u1, 2, unsigned',
        'device_load 0, i32, xy, r6_r7, u0_u1, 4, unsigned',
        'device_load 0, i32, xyzw, r8_r9_r10_r11, u0_u1, 40, unsigned',
        'device_load 0, i32, x, r12, u0_u1, 44, unsigned', 'wait 0',
        # Fragment coordinates: two adjacent columns per lane, Morton order.
        'and r16, r15, 6', 'asr r16, r16, 1',
        'and r19, r15, 16', 'asr r19, r19, 2', 'iadd r16, r16, r19',
        'and r17, r15, 1', 'imadd r17, r17, 2, 0',
        'and r19, r15, 8', 'asr r19, r19, 1', 'iadd r17, r17, r19',
        # Clamped cooperative weight row and activation row, as in Metal.
        'asr r19, r15, 1', 'iadd r19, r19, r13', 'isub r20, r9, 1',
        'icmpsel ult, r19, r19, r9, r19, r20',
        'imadd r21, r19, r8, 0',
        'asr r19, r15, 2', 'iadd r19, r19, r14', 'isub r20, r10, 1',
        'icmpsel ult, r19, r19, r10, r19, r20',
        'imadd r22, r19, r11, 0',
        # Weight staging index: [K/8][row/8][K%8][row%8].
        'and r23, r15, 1', 'imadd r23, r23, 16, 0',
        'and r24, r15, 1', 'mov r20, 1024', 'imadd r24, r24, r20, 0',
        'asr r19, r15, 4', 'imadd r24, r19, 64, r24',
        'asr r19, r15, 1', 'and r19, r19, 7', 'iadd r24, r24, r19',
        # Activation staging index: [K/8][token/8][token%8][K%8].
        'and r25, r15, 3', 'imadd r25, r25, 8, 0',
        'and r26, r15, 3', 'mov r20, 256', 'imadd r26, r26, r20, 0',
        'asr r19, r15, 5', 'imadd r26, r19, 64, r26',
        'asr r19, r15, 2', 'and r19, r19, 7', 'imadd r26, r19, 8, r26',
        'mov r20, 2048', 'iadd r26, r26, r20',
        # Fragment local indices for the first K slice.
        'asr r19, r15, 5', 'and r20, r19, 1', 'mov r27, 256',
        'imadd r27, r20, r27, r17', 'imadd r27, r16, 8, r27',
        'asr r19, r19, 1', 'imadd r28, r19, 128, r17',
        'imadd r28, r16, 8, r28', 'mov r20, 2048', 'iadd r28, r28, r20',
        'mov r18, 0',
    ]
    s += [f'mov r{i}, 0' for i in range(32, 48)]
    if scaled:
        at = s.index('imadd r22, r19, r11, 0') + 1
        s[at:at] = ['device_load 0, i32, xy, r62_r63, u0_u1, 6, unsigned', 'wait 0',
                     'device_load 0, i32, x, r31, r62_r63, r22, unsigned', 'wait 0']
    if mapped:
        at = s.index('imadd r22, r19, r11, 0')
        s[at:at+1] = ['imadd r30, r19, 3, 60',
            'device_load 0, i32, xy, r22_r23, u0_u1, r30, unsigned', 'wait 0']
    if pair:
        s += [f'mov r{i}, 0' for i in range(64, 80)]
        s += ['device_load 0, i32, xy, r80_r81, u0_u1, 6, unsigned',
              'device_load 0, i32, xy, r82_r83, u0_u1, 8, unsigned',
              'device_load 0, i32, xy, r84_r85, u0_u1, 10, unsigned',
              'device_load 0, i32, x, r86, u0_u1, 52, unsigned', 'wait 0']
        for j in range(17):
            s += [f'mov r30, {j*128}', 'iadd r30, r30, r15',
                  'device_load 0, i8, x, r60, r82_r83, r30, unsigned', 'wait 0',
                  'mov r19, 10240', 'iadd r30, r30, r19',
                  'threadgroup_store i8, x, r60l, r30l, 0']
        for r, value in ((88, -1.4426950408889634), (89, 1e-6)):
            bits = struct.unpack('<I', struct.pack('<f', value))[0]
            s += [f'mov r{r}, {bits}']
    s += ['asr r19, r15, 5', 'and r20, r19, 1', 'imadd r62, r20, 32, r13',
          'asr r19, r19, 1', 'imadd r63, r19, 16, r14',
          'loop:', 'threadgroup_barrier']
    if mapped:
        # Dequantize each cooperative 16-value row into exactly the half
        # operands consumed by Metal's IQ2/Q2 SIMD matrix templates.
        for projection in range(2 if pair else 1):
            ptr = ('r80', 'r81') if projection else ('r4', 'r5')
            s += ['iadd r19, r21, r18', 'asr r19, r19, 8',
                  f'imadd r19, r19, {66 if pair else 84}, 0',
                  f'mov r54, {ptr[0]}', f'mov r55, {ptr[1]}',
                  'iadd r54_r55, r54_r55, r19']
            if pair:
                s += ['device_load 0, i16, x, r59l, r54_r55, 0, unsigned',
                      'and r29, r18, 255', 'asr r29, r29, 2', 'iadd r29, r29, 2',
                      'mov r56, r54', 'mov r57, r55', 'iadd r56_r57, r56_r57, r29',
                      # IQ2 blocks have a two-byte header. A 32-bit device
                      # load silently aligns down; join aligned halfwords.
                      'device_load 0, i16, x, r58, r56_r57, 2, unsigned',
                      'device_load 0, i16, x, r19, r56_r57, 3, unsigned',
                      # Both grid-index bytes of this lane's 16 values.
                      'asr r20, r23, 3',
                      'device_load 0, i8, xy, r98_r99, r56_r57, r20, unsigned', 'wait 0',
                      'bfi r58, r58, r19, 16, mask 0xffff',
                      'asr r19, r58, 28', 'and r19, r19, 15', 'convert u32_to_f, r19, r19, rte',
                      'fadd32 r19, r19, 0.5', 'fmul32 r59, r59l, r19', 'fmul32 r59, r59, 0.25']
                s += [x for h in range(2) for x in (
                      'asr r19, r23, 3', f'iadd r19, r19, {h}', 'imadd r19, r19, 7, 0',
                      'asr r20, r58, r19', 'and r20, r20, 127',
                      'mov r30, 12288', 'iadd r30, r30, r20',
                      f'threadgroup_load i8, x, r{100+h}l, r30l, 0')] + ['wait 0']
            else:
                s += ['and r19, r18, 255', 'iadd r19, r19, r23', 'asr r19, r19, 4',
                      'device_load 0, i8, x, r56, r54_r55, r19, unsigned',
                      'device_load 0, i16, xy, r58l_r58h, r54_r55, 40, unsigned', 'wait 0',
                      'and r60, r56, 15', 'asr r56, r56, 4',
                      'convert u32_to_f, r60, r60, rte', 'convert u32_to_f, r56, r56, rte',
                      'fmul32 r59, r58h, r56', 'fmul32 r58, r58l, r60',
                      'asr r56, r19, 1', 'and r56, r56, 3', 'imadd r56, r56, 2, 0',
                      'and r29, r19, 1', 'imadd r29, r29, 16, 16',
                      'asr r19, r19, 3', 'imadd r29, r19, 32, r29']
                for v in range(4):
                    regs = '_'.join(f'r{72+v*4+i}' for i in range(4))
                    s += [f'device_load 0, i8, xyzw, {regs}, r54_r55, r29, unsigned', 'iadd r29, r29, 4']
                s += ['wait 0']
            for j in range(16):
                if pair:
                    if j % 8 == 0:
                        s += [f'imadd r61, r{98+j//8}, 8, 0', 'mov r30, 10240', 'iadd r61, r61, r30']
                    s += [f'iadd r30, r61, {j%8}', 'threadgroup_load i8, x, r60l, r30l, 0',
                          'convert u16_to_f, r60, r60l, rte',
                          f'asr r19, r{100+j//8}, {j%8}', 'and r19, r19, 1',
                          'fmul32 r60, r60, r59', 'mov r30, 2147483648',
                          'imadd r19, r19, r30, 0', 'xor r60, r60, r19', 'fadd32 r60l, r60, -0.0']
                else:
                    s += [f'asr r60, r{72+j}, r56', 'and r60, r60, 3', 'convert u32_to_f, r60, r60, rte',
                          'fmadd32 r60l, r58, r60, r59.neg']
                off = (j//8)*512 + (j%8)*8 + projection*3072
                s += [f'mov r30, {off}', 'iadd r30, r30, r24',
                      'threadgroup_store i16, x, r60l, 0, r30l']
    elif kind == 'q8':
        s += ['iadd r19, r21, r18', 'asr r19, r19, 5', 'imadd r19, r19, 34, 0',
              'mov r54, r4', 'mov r55, r5', 'iadd r54_r55, r54_r55, r19',
              'device_load 0, i16, x, r59l, r54_r55, 0, unsigned', 'wait 0',
              'iadd r29, r23, 2']
    else:
        s += ['iadd r29, r21, r18', 'iadd r29, r29, r23']
    # Issue all 16 weight loads (four 4-wide loads) before one wait; the
    # serial load/wait pairs left the tile staging latency-bound.
    if not mapped:
        size = 8 if kind == 'q8' else 16 if kind == 'f16' else 32
        base = 'r54_r55' if kind == 'q8' else 'r4_r5'
        for v in range(4):
            regs = '_'.join(f'r{W+v*4+i}' for i in range(4))
            s += [f'device_load 0, i{size}, xyzw, {regs}, {base}, r29, unsigned', 'iadd r29, r29, 4']
        s += ['wait 0']
    for j in range(0 if mapped else 16):
        if kind == 'q8':
            s += [f'convert s8_to_f, r60, r{W+j}, rte', 'fmul32 r60l, r60, r59l']
            src = 'r60l'
        elif kind == 'f32':
            s += [f'fadd32 r60l, r{W+j}, -0.0']
            src = 'r60l'
        else:
            src = f'r{W+j}l'
        off = (j // 8) * 512 + (j % 8) * 8
        s += [f'mov r30, {off}', 'iadd r30, r30, r24',
              f'threadgroup_store i16, x, {src}, 0, r30l']
    s += ['iadd r29, r22, r18', 'iadd r29, r29, r25']
    for v in range(2):
        regs = '_'.join(f'r{X+v*4+i}' for i in range(4))
        s += [f'device_load 0, i32, xyzw, {regs}, r6_r7, r29, unsigned', 'iadd r29, r29, 4']
    s += ['wait 0']
    for j in range(8):
        if scaled:s += [f'fmul32 r{X+j}, r{X+j}, r31']
        s += [f'fadd32 r60l, r{X+j}, -0.0', f'iadd r30, r26, {j}',
              'threadgroup_store i16, x, r60l, 0, r30l']
    # All groups stage the tiles; only groups owning valid output fragments
    # execute the matrix operations, as in Metal's routed matrix kernels.
    s += ['threadgroup_barrier', 'if_icmp r0l, ult, r62, r9, 1',
          'if_icmp r0l, ult, r63, r10, 1']
    for k in range(4):
        for i in range(4):
            s += [f'mov r30, {k*512+i*64}', 'iadd r30, r30, r27',
                  f'threadgroup_load i16, xy, r{48+i}l_r{48+i}h, 0, r30l']
        for i in range(2):
            s += [f'mov r30, {k*256+i*64}', 'iadd r30, r30, r28',
                  f'threadgroup_load i16, xy, r{52+i}l_r{52+i}h, 0, r30l']
        for i in range(8):
            acc = f'r{32+i*2}_r{33+i*2}'
            s += [f'simd_matrix_fmadd32 {acc}, r{52+i//4}l_r{52+i//4}h, r{48+i%4}l_r{48+i%4}h, {acc}']
        if pair:
            for i in range(4):
                s += [f'mov r30, {3072+k*512+i*64}', 'iadd r30, r30, r27',
                      f'threadgroup_load i16, xy, r{48+i}l_r{48+i}h, 0, r30l']
            for i in range(8):
                acc = f'r{64+i*2}_r{65+i*2}'
                s += [f'simd_matrix_fmadd32 {acc}, r{52+i//4}l_r{52+i//4}h, r{48+i%4}l_r{48+i%4}h, {acc}']
    s += ['pop_exec r0l, 2', 'iadd r18, r18, 32', 'while_icmp r0l, ult, r18, r8, 1',
          'jmp_exec_any pc+loop', 'pop_exec r0l, 1',
          'asr r19, r15, 5', 'and r20, r19, 1',
          'imadd r13, r20, 32, r13', 'iadd r13, r13, r17',
          'asr r19, r19, 1', 'imadd r14, r19, 16, r14', 'iadd r14, r14, r16']
    for i in range(8):
        s += [f'iadd r19, r14, {i//4*8}', f'iadd r20, r13, {i%4*8}',
              'if_icmp r0l, ult, r19, r10, 1']
        if mapped:
            s += ['imadd r30, r19, 3, 61',
                  'device_load 0, i32, x, r31, u0_u1, r30, unsigned', 'wait 0',
                  'iadd r29, r31, r20']
        else:
            s += ['imadd r29, r19, r12, r20']
        if pair:
            s += ['imadd r30, r19, 3, 62', 'device_load 0, i32, x, r30, u0_u1, r30, unsigned', 'wait 0',
                  'device_load 0, i32, x, r87, r84_r85, r30, unsigned', 'wait 0']
        for j in range(2):
            s += ['if_icmp r0l, ult, r20, r9, 1']
            if pair:
                g, u = f'r{32+i*2+j}', f'r{64+i*2+j}'
                s += ['if_fcmp r0l, gt, r86, r89, 1',
                      f'fcmpsel lt, {g}, {g}, r86, {g}, r86',
                      f'fcmpsel lt, {u}, {u}, r86, {u}, r86',
                      'fadd32 r56, r86.neg, -0.0',
                      f'fcmpsel gt, {u}, {u}, r56, {u}, r56', 'pop_exec r0l, 1',
                      f'fmul32 r56, {g}, r88', 'exp2 r56, r56',
                      'fadd32 r56, r56, 1.0', 'rcp r56, r56',
                      f'fmul32 {g}, {g}, r56', f'fmul32 {g}, {g}, {u}',
                      f'fmul32 {g}l, {g}, r87', f'fadd32 {g}, {g}l, -0.0']
            s += [
                  f'device_store 0, i32, x, r{32+i*2+j}, r2_r3, r29, unsigned, lsl 0, 0',
                  'pop_exec r0l, 1', 'iadd r29, r29, 1', 'iadd r20, r20, 1']
        s += ['pop_exec r0l, 1']
    s += ['wait 0', 'stop']
    # The local base is a byte address. Use base+0, as Mesa does; the local
    # index operand has a different scaling contract from device_load.
    expanded = []
    for line in s:
        if line.startswith(('threadgroup_load i16', 'threadgroup_store i16')):
            expanded += ['imadd r30, r30, 2, 0', line.replace('0, r30l', 'r30l, 0')]
        else:
            expanded.append(line)
    s = expanded
    s = [line.replace('mov ', 'mov_imm ', 1) + ', 0' if line.startswith('mov ') and
         line.rsplit(', ', 1)[1].isdigit() else line for line in s]
    return bytes(assemble_multiline(s))


if __name__ == '__main__':
    for kind in ('q8', 'f16', 'f32', 'iq2', 'q2', 'f16_scaled'):
        blob = matrix_kernel(kind)
        Path(f'asahi/mma-{kind}.bin').write_bytes(blob)
        print(kind, len(blob))
