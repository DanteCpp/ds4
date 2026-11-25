#!/usr/bin/env python3
"""Compile src2/graph.cl (fp_small load-batching variant) with the pinned Mesa
asahi_clc and write variant2/asahi/graph_kernels.h. Same parsing as
asahi/build_graph.py; outputs stay in this directory."""
import re, struct, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'asahi'))
sys.dont_write_bytecode = True
from build_mma import matrix_kernel
B = ROOT / 'asahi/toolchain/build'
O = HERE / 'variant2'; (O / 'asahi').mkdir(parents=True, exist_ok=True)
def run(*a): subprocess.run([str(x) for x in a], check=True)
run(B / 'src/compiler/clc/mesa_clc', '-o', O / 'g.spv', HERE / 'src2/graph.cl', '--', '-cl-std=CL2.0')
run('spirv-link', '--use-highest-version', '--allow-pointer-mismatch', '--create-library', O / 'g.spv',
    '/usr/share/clc/spirv64-mesa3d-.spv', '-o', O / 'gl.spv')
run(B / 'src/asahi/clc/asahi_clc', O / 'gl.spv', O / 'libagx_shaders.h', O / 'graph_kernels.c')
text = (O / 'graph_kernels.c').read_text()
out = ['/* variant2 */', '#include <stdint.h>']; entries = {}; offset = 0
mapping = re.search(r"const uint32_t \*libagx_g13x\[.*?\] = \{(.*?)\};", text, re.S).group(1)
selected = set(re.findall(r"=\s*(\w+)", mapping))
for symbol, data in re.findall(r"static const uint32_t (\w+)\[\d+\] = \{(.*?)\};", text, re.S):
    if symbol not in selected: continue
    name = re.fullmatch(r"(\w+)_0_g13[gx]", symbol).group(1)
    words = [int(x, 16) for x in re.findall(r"0x[0-9a-f]+", data)]
    blob = struct.pack('<' + 'I' * len(words), *words)
    preamble, main, size, binary = struct.unpack_from('<4I', blob)
    regs, pregs, pushes = struct.unpack_from('<3H', blob, 24)
    ro, rb, rs = struct.unpack_from('<IHH', blob, 16)
    local = struct.unpack_from('<H', blob, 36)[0]; wg = struct.unpack_from('<3H', blob, 30)
    if name == 'fp_small': (O / 'fp_small.bin').write_bytes(blob[44:44 + binary]); print('fp_small regs', regs, 'bytes', binary)
    out.append(f"static const uint32_t graph_{name}[] = {{" + ",".join(hex(w) for w in words[11:]) + "};")
    entries[name] = f"{{graph_{name},{binary},{offset},{main},{regs},{local},{wg[0]},{preamble},{pregs},{ro},{rb},{rs},{pushes}}}"
    offset = (offset + binary + 127) & ~127
for kind in ('q8', 'f16', 'f32', 'iq2', 'q2', 'f16_scaled'):
    name = 'mma_' + kind; blob = matrix_kernel(kind); blob += bytes((-len(blob)) % 4)
    words = struct.unpack('<' + 'I' * (len(blob) // 4), blob)
    out.append(f'static const uint32_t graph_{name}[] = {{' + ','.join(hex(w) for w in words) + '};')
    regs, shared = (184, 12416) if kind == 'iq2' else (128, 6144)
    entries[name] = f'{{graph_{name},{len(blob)},{offset},0,{regs},{shared},128,0,0,0,0,0,4}}'
    offset = (offset + len(blob) + 127) & ~127
enum = (ROOT / 'ds4_asahi.h').read_text().split('enum ds4_asahi_op {', 1)[1].split('};', 1)[0]
order = [n.lower() for n in re.findall(r'AG_([A-Z_0-9]+)', enum) if n != 'OP_COUNT']
out.append("static const struct {const void *data; unsigned bytes,offset,main_offset,regs,local_size,workgroup,preamble,preamble_regs,rodata_offset,rodata_base,rodata_size,pushes;} graph_kernels[] = {" + ",\n".join(entries[n] for n in order) + "};")
(O / 'asahi/graph_kernels.h').write_text('\n'.join(out) + '\n')
print('ok', offset)
