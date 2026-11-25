# aurora-eval: ds4 graph kernels, pinned Mesa 26.2.5 vs aurora-wip compiler

Question: would running ds4 on the aurora driver stack make it faster?
The native Asahi backend uses no Mesa runtime: it calls the kernel asahi DRM
uAPI directly, and the kernel is already linux-aurora. So the only part of
aurora that can change it is the offline compiler (`asahi_clc` and NIR). This
directory A/Bs that compiler. Nothing outside this directory was modified.

## Compilers
- A, pinned: `asahi/toolchain/build`. Upstream Mesa 26.2.5 (pin ddaf85e),
  debugoptimized build. asahi_clc sha256 f70c579c...
- B, aurora: `/home/dante/Projects/aurora/mesa/build`. aurora-wip HEAD
  4bab68baf3c (2026-11-24), release build, used as-is without rebuilding.
  asahi_clc sha256 55025037...
- The SPIR-V from both `mesa_clc` builds is byte-identical, so every
  difference comes from the backend. `aurora-backend-pinnedspv/` (pinned
  SPIR-V into the aurora backend) matches `aurora/` exactly.

## Blob header incompatibility (asahi/build_graph.py cannot parse aurora output)
Aurora's `struct agx_precompiled_kernel_info` is 64 bytes. Upstream 26.2.5's
is 44 bytes. Aurora inserts `preamble_size` (u32) after `main_size`, which
moves every later field by 4 bytes. It also appends `scratch_size`,
`agx3_spectpr_scratch_size`, `agx3_staging_*`, `printf_uniform` and
`agx3_tps_size`.

| field | 26.2.5 offset | aurora offset |
|---|---:|---:|
| binary_size | 12 | 16 |
| rodata {offset,base,size16} | 16 | 20 |
| nr_gprs, nr_preamble_gprs, push_count | 24 | 28 |
| workgroup_size[3] | 30 | 34 |
| local_size | 36 | 40 |
| scratch_size | - | 44 |
| machine code starts at | 44 (words[11:]) | 64 (words[16:]) |

The unmodified build_graph.py would read garbage and strip the wrong header
length. `build_graph_eval.py --layout aurora` handles the new layout. It emits
a `graph_kernels.h` in the same format as the original, so the runtime is
used unchanged. Aurora's asahi_clc is built with NDEBUG, so its "G13 must not
spill" assert is compiled out. The script checks scratch itself: every kernel
has 0 scratch and 0 TPS. G13 kernels are compiled with `key.dev.chip = G13X`,
and the AGX3-only passes stay off for g13g/g13x.

## Results
- Static comparison (`compare.txt`, `compare.csv`, `*/disasm/`): 65
  compiler-built kernels. Main-shader instructions total 26954 for pinned and
  26754 for aurora (-0.7%). Binary bytes total 192400 for pinned and 190948
  for aurora. GPR totals are equal. 8 binaries are identical. The large gains
  are in the IQ2 decode kernels, where aurora vectorises scalar `i32 x` loads
  into `xyzw`:
  - fp_iq2: 456 -> 404 instructions, 85 -> 61 loads
  - fp_moe_gate: 952 -> 900 instructions, 136 -> 112 loads
  - fp_pair_iq2: 944 -> 892 instructions
  - rope: 100 -> 87 instructions, 48 -> 40 regs

  Small regressions:
  - fp_small_dual (the compressor kernel): 648 -> 658 instructions
  - hc_mix: 434 -> 441 instructions, 80 -> 88 regs
  - fp_small: 72 -> 80 regs

  flash_attn, hc_pre_norm, hc_split, fp_q8 and q_kv_norm have the same counts.
  The hand-assembled `mma_*` prefill kernels bypass the compiler and are
  unchanged.
- Correctness: test-graph, test-flash, test-metal-math, test-parity,
  test-matrix and test-mma all PASS for both variants (`results/*-test-*.log`).
  The hot-kernel bench output checksums are bit-identical.
- Timing (`results/ab-summary.md`): 6 runs per arm, run in ABAB order and then
  BABA. Each run is the median of 8 blocks of 64 repetitions, timed with the
  firmware device clock.

| kernel (DS4 Flash shape) | pinned µs | aurora µs | B/A |
|---|---:|---:|---:|
| compressor pair, K=4096 width 512 (fp_small_dual) | 44.69 | 44.72 | 1.001 |
| compressor + indexer, widths 1024+256 | 108.27 | 108.27 | 1.000 |
| fp_moe_gate, 6 experts IQ2 4096->2048 gate+up | 612.25 | 557.35 | 0.910 |
| fp_moe_down, 6 experts Q2_K 2048->4096 | 322.31 | 309.38 | 0.960 |
| fp_iq2, 4096->2048 | 76.77 | 67.58 | 0.880 |
| fp_q8, 4096->4096 | 82.37 | 81.86 | 0.994 |
| fp_small, F16 4096->1024 | 90.11 | 88.37 | 0.981 |

Run-to-run spread was 1% or less in every row. There were 0 asahi GPU
fault/timeout lines in the kernel log during the runs.

## What this means for decode
Routed MoE costs about 43 x (612 + 322) µs = 40 ms of GPU time per token with
pinned and about 37 ms with aurora, a saving of roughly 3 ms/token. A token
currently takes 420-670 ms (1.5-2.4 tok/s), and SSD read completion alone
accounts for 230-270 ms of that. The expected end-to-end gain is therefore
about 0.5-0.7%, well inside the run-to-run noise documented in RESULTS.md.
Aurora does not close the gap to Metal on the compressor or attention+indexer
kernels (1.000).

## Reproduce (from the ds4 root)
    export PYTHONDONTWRITEBYTECODE=1
    python3 asahi/aurora-eval/build_graph_eval.py --mesa asahi/toolchain/build --layout pinned --out asahi/aurora-eval/pinned
    python3 asahi/aurora-eval/build_graph_eval.py --mesa /home/dante/Projects/aurora/mesa/build --layout aurora --out asahi/aurora-eval/aurora
    python3 asahi/aurora-eval/compare.py asahi/aurora-eval/pinned asahi/aurora-eval/aurora --csv asahi/aurora-eval/compare.csv --disasm
    make -f asahi/aurora-eval/eval.mk -j8 all
    for v in pinned aurora; do for t in test-graph test-flash test-metal-math test-parity test-matrix test-mma; do asahi/aurora-eval/variants/$v/$t; done; done
    python3 asahi/aurora-eval/run_ab.py 6

`pinned/graph_kernels.h` is identical to the shipped `asahi/graph_kernels.h`
apart from the generator comment on line 1.

## Files
- `build_graph_eval.py`: parameterised copy of asahi/build_graph.py that
  handles both header layouts. Outputs go to `<out>/`, with per-kernel
  `bin/*.bin` and `stats.json`.
- `build_mma.py`: copy of asahi/build_mma.py with the vendor path fixed.
- `compare.py`: per-kernel static diff. Disassembles with
  tools/asahi_smoke/vendor/applegpu.
- `eval.mk`: builds `variants/{pinned,aurora}/`. Each variant compiles its own
  copy of ds4_asahi.c, because a quoted `#include "asahi/graph_kernels.h"`
  ignores `-I` ordering.
- `hot_kernel_bench.c`: new microbenchmark for the decode-hot matvecs.
- `run_ab.py`: alternating A/B runner that writes `results/`.

## gpubench: stock vs aurora Vulkan driver (2026-11-24)

gpubench/stock.jsonl and gpubench/aurora.jsonl hold two alternating rounds of gpubench-vk (depth 1, 5 x 600 ms runs) with
VK_DRIVER_FILES set to /usr/share/vulkan/icd.d/asahi_icd.json (stock 26.2.5) or
../aurora/mesa/build/src/asahi/vulkan/asahi_devenv_icd.aarch64.json (Borealis 4bab68baf3).
Throughput metrics (us_per_submit, gflops, gbps) are within +/-3% except submit.empty (aurora 7% faster)
and compute.fp16 (aurora 11-13% slower). The gpu_us metric is not comparable across the two drivers
(stock reports ~31 us for kernels that take ~470 us per submit), so it is ignored.
sync.signal and mem.buffer produced no ok rows with these flags.

### Queue depths 1/4/16

gpubench/depth-stock.jsonl and depth-aurora.jsonl: submit.empty, compute.light, compute.heavy, render.light at depths 1,4,16,
two alternating rounds per driver. Every us_per_submit median is within 3% of the other driver (run spread about 1%),
except submit.empty at depth 1 (aurora 7% faster). The 15-45% gains seen earlier in a single sequential run did not reproduce.
