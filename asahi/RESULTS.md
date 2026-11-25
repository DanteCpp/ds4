# Native Asahi GPU graph validation — 2026-11-16

Machine: Apple M1 Max, G13C, 64 GiB; Linux
`7.2.11-14-1-ARCH` aarch64; GCC 16.1.1.
Model: `DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf`,
86,720,111,488 bytes (80.76 GiB), all 43 layers. No Qwen model was used.

## Single-token decode, grouped expert reads and F16 compressor projections

Tested on the M1 Max identified above, with the same Flash IQ2XXS/AProjQ8
GGUF, 16 GiB total weight-cache budget and built-in expert hotlist in both
binaries. Decode queues missing gate/up and down ranges from the six selected
experts together, with gate/up first. The original cache admission order is
preserved. The aligned K=4096 F16 compressor pair uses vector loads and
reuses each input vector for two output rows, retaining the two FP32 reduction
stages and the original APE addition.

| Warm-weight GPU time per operation | Original Asahi | Updated Asahi | Published M1 Max Metal |
|---|---:|---:|---:|
| Pair, K=4096, width 512 | 87.82 µs | 44.70 µs | 26.87 µs |
| Attention and indexer, widths 1024 and 256 | 208.98 µs | 108.15 µs | 48.59 µs |

The Asahi numbers are median firmware command times across eight measured
blocks, each with 64 repetitions and one submission per shape. Shape order
alternates across blocks and the first warm-up block is discarded. Run
`make asahi/bench-compressor && ./asahi/bench-compressor` and divide the
batch `device_ms` by 64. The last column is a separate contributor benchmark.
Metal executes the four projections in one quad dispatch. Asahi executes two
pair dispatches. [Metal measurements and methodology](https://github.com/antirez/ds4/pull/1014)

For the full model, each fresh process starts with a 16-token prefix from
`asahi/streaming-workload.txt`, a context allocation of 256, and 32
teacher-forced decode tokens. Startup preload is outside timing. In the
profiled runs the number of misses and requested bytes agreed at **every
decode position**. Across the 31 steady positions, the original code made
271.06 read submissions per token (one per miss). The grouped code made
38.23, with both reading 609.90 MiB/token. These are requested file bytes.
In separate verification runs both the grouped-only binary and the version
including the new shader matched the original byte for byte on all 32
full-vocabulary FP32 rows (129,280 logits per row).

Profiler-off steady decode throughput (tokens/s), four fresh runs per binary.
The first block used original, updated, updated, original order. The second
block reversed that order. Columns give each binary’s runs in time order.

| Version | Run 1 | Run 2 | Run 3 | Run 4 |
|---|---:|---:|---:|---:|
| Original | 1.82 | 1.15 | 1.13 | 1.12 |
| Grouped reads and specialized compressor | 2.44 | 2.31 | 1.08 | 1.10 |

Exposed read-completion time in the separate grouped-reads-only profiled A/B
averaged 242.7 ms/token for the original and 230.8 ms/token for grouped reads.
Individual control means spanned 213.7–271.7 ms/token. SSD and OS cache state
were uncontrolled across processes. Throughput varied widely even at identical
miss counts. The kernel and submission improvements are reproducible here;
a stable percentage improvement in whole-model decode remains unestablished.

The local benchmark binaries, CSVs, firmware profiles, control/candidate
FP32 rows and the commands used are in
[`read-group-1795000292`](baseline/read-group-1795000292/). Reproduce timing with
`./ds4-bench-asahi --model <Flash-GGUF> --prompt-file asahi/streaming-workload.txt --ssd-streaming-cache-experts 16GB --ctx-start 16 --ctx-max 16 --ctx-alloc 256 --gen-tokens 32 --teacher-forced-decode --warmup-runs 0 --csv asahi/decode.csv`.

## Native SIMD matrix implementation — 2026-11-18

The seven requested implementation areas now have corresponding native paths.
This is implementation and Asahi validation evidence. **Numerical, quality and
performance parity with an actual Metal run is still unverified**: no Metal
device or reference capture was available on this Linux host.

* Dense Q8/F16 prefill uses native `simd_matrix_fmadd32`, with the Metal
  64-row × 32-token × 32-K tile, four SIMD groups, 6 KiB shared half operands
  and FP32 accumulators. Partial rows/tokens are bounded. F16 HC projections
  multiply RMS scales during staging.
* IQ2 prefill fuses gate/up, reuses activations, uses the compact 2,176-byte
  grid/sign table, and applies SwiGLU/routing with half-rounded intermediate
  storage. Q2 down uses the same matrix instruction. Expert mappings retain
  selected-slot order and fill up to 32 token columns.
* The eight-token prefill cap is removed. The graph follows Metal's chunk
  policy, shares attention/head scratch, and reads router results once per
  layer. Causal KV/compressor updates remain ordered within each layer.
* Q low-rank/KV normalization is fused. RMS now matches Metal's virtual
  thread count and 32-partial tree. The HC pre kernel preserves Metal's
  single-row `rsqrt` versus batch `1/sqrt` distinction.
* Dependency tracking covers dense/expert matrices, strided activation rows,
  RMS, HC, Q/KV, FlashAttention, compressor operations, routing and copies.
  Four arenas retain independent arguments and queued-weight pins.
* The earlier compact decode IQ2, projection/compressor/HC fusions, removal
  of inference row/scratch caps, matching streaming eligibility, and default
  unmodified Mesa compiler policy are retained. Checkpoint version is now
  `0xa5000004`; previous Asahi arithmetic contracts are rejected.

The native matrix tests cover 96 dense/scaled cases, widths through 32,768,
partial 64×32 tiles, and an independent FP64 half-operand oracle. Worst
observed relative L2 is below 6.5e-6. Routed-expert tests cover tails through
65 tokens. Existing FP32/attention thresholds are unchanged. The new
half-output test uses the standard FP32 dot error bound propagated through
SwiGLU, plus half-storage rounding; it does not pretend FP64 accumulation
must produce the same half bin at every midpoint.

Live-model tests pass with bit-identical logits for 16-versus-32-token matrix
chunks at positions 32, 64, 128 and 160, with teacher-forced decode after
each. Small-batch partitions also match exactly at positions 1, 7, 8, 9,
17, 129 and 137 and after subsequent decode. Checkpoint replay, prefix
reuse, invalidation replay and sampling pass. One-token prefill now uses
the ordinary vector graph, matching Metal's dispatch choice.
The strict serial-versus-batch diagnostic and real-Metal comparator retain
their original thresholds; passing chunk invariance does not replace them.

The current strict serial diagnostic **fails**. Its one-token prefill and
following decode now match exactly, but prefill at position 7 has relative
L2 `0.0235986`, maximum absolute error `0.716852`, and matching top-1 `983`.
This exceeds the unchanged `2e-5` / `2e-3` gate. The diagnostic compares
vector and batched Asahi arithmetic; it is not a Metal reference capture.

Final timing uses the same workload and command as the historical reproduction
below: 16 GiB cache, context allocation 256, frontier 32, eight teacher-forced
decode tokens and no workload warm-up. All GPU tests completed before timing.

| Current implementation | Prefill tokens/s | Decode tokens/s | Steady decode tokens/s |
|---|---:|---:|---:|
| Serial prefill control | 1.27 | 1.54 | 1.47 |
| Native SIMD matrix prefill | 5.62 | 1.75 | 1.70 |

The observed prefill ratio is 4.43×. These are single runs with startup preload;
OS file-cache state was not reset. Different prefill arithmetic can change
subsequent expert traffic. This does not establish a general speedup, a
before/after decode improvement, or performance parity with Metal.

Current reproduction logs: `full-parity-operators.log`,
`full-parity-final-build-test.log`, `full-parity-serial-diagnostic.log`,
`full-parity-prefill-small.log`, `full-parity-prefill-mma.log`, and
`full-parity-session.log`. Final timing CSVs are `full-parity-serial.csv`
and `full-parity-matrix.csv`, with matching `*-bench.log` files. Timings
below the historical heading refer to the older register-only prefill
implementation.

## Earlier register-only prefill work — 2026-11-18

This revision changes all seven areas identified in the backend comparison.
It does **not establish full Metal parity**. No actual Metal execution was
available on this Linux machine. The historical measurements below describe
the earlier implementation and must not be treated as current results.

| Area | Implemented in this revision |
|---|---|
| IQ2 experts | 2,176-byte local grid/sign table, two SIMD groups, four rows per group, activation reuse across rows and gate/up. Expanded table restricted to legacy diagnostics. |
| Fusion | Dual Q/KV projection; Q/KV RMS/RoPE/FP8/FP16 cache write; compressor dual projection plus APE/state update; pooled compressor RMS/RoPE/quantization/store/roll; HC RMS/projection, split/Sinkhorn/weighted sum/norm, Q8 projection/HC expansion, and shared+routed add/HC expansion. |
| Tiling | No inference 4,096-row cap or partial-sum scratch limit. Cache tiles remain bounded by their 16 MiB allocation size. Legacy assembly alone retains scratch limits. |
| Streaming | Split only with a ready subset, at least three misses, four decode tokens and minimum complete-expert residency. Capacity accounts for pinned dense allocations. |
| Commands | Four arenas, normal preamble/constant USC packets, dependency tracking for vector matrices/fill/copy, conservative barriers elsewhere. |
| Math | Unmodified pinned Mesa compiler; normal constant promotion and FP contraction; ordinary exp. Explicit storage-half rounding preserves the attention/KV contract. |
| Prefill | Layer-major chunks up to eight tokens; four-token Q8/F16/F32 matrices; two-token IQ2 gate/up and Q2 down matrices grouped by selected expert; batched compressor projections; causal state updates; final-token LM head. |

### Validation and limits

Native runtime, graph, legacy matrix, preload, cache, FP64 matrix/expert,
FP64 FlashAttention and fusion/dependency tests pass. New tests exercise
1–9-token dense tails, 1–8-token expert tails, repeated experts in different
slots, widths through 32,768, a 5,001-row matrix, and four-arena rollover.
The independent FP64 attention thresholds remain unchanged (5e-6 absolute
and relative L2). With ordinary compiler math, fused-versus-unfused RoPE
checks use a 5e-6 absolute tolerance instead of bit identity.

The live model passes checkpoint replay, prefix reuse, invalidation replay,
sampling and greedy exclusion. Prefill chunk partitioning (three versus eight
tokens) and subsequent teacher-forced decode are required to match bit for bit
at frontiers 1, 7, 8, 9, 17, 129 and 137. This covers the raw-ring wrap and
ratio-4/ratio-128 compressor boundaries. Checkpoint version is `0xa5000003`.

The strict serial/vector versus matrix-prefill diagnostic is **not passing**.
Different reduction orders produce small activation changes; state comparison
shows that KV quantization can amplify these into larger subsequent decode
logit differences. Its thresholds have not been relaxed. It is available as
`DS4_TEST_SERIAL_PREFILL=1 make test-asahi-prefill DS4_TEST_MODEL=...`.
Chunk invariance and FP64 operator agreement do not replace a real Metal
logit/routing/quality comparison.

In the final strict diagnostic, prefill at token 1 had relative L2
`8.52565e-6`, maximum error `0.000193596`, and matching top-1 `7249`.
Decode at token 2 had relative L2 `0.000779492`, maximum error `0.0294414`,
and matching top-1 `294`; it fails the unchanged diagnostic gate
(relative L2 < 2e-5, maximum absolute error < 2e-3, matching top-1).
The actual-Metal comparator keeps its original, separate thresholds.

### Separate prefill/decode timing

One serial-control run followed by one matrix-prefill run, each with startup
preload, 16 GiB total weight cache, context allocation 256, frontier 32,
eight teacher-forced decode tokens, no workload warm-up, and
`asahi/streaming-workload.txt` (SHA256
`7ebb2a1748efd6c304fabdf27b8e85320cce2f163ce67e2febc684c9e41b6ce5`):

| Current implementation | Prefill tokens/s | Decode tokens/s | Steady decode tokens/s |
|---|---:|---:|---:|
| Serial prefill control | 2.74 | 3.01 | 3.03 |
| Layer-major matrix prefill | 4.98 | 3.00 | 2.98 |

This is a 1.82× prefill speedup in this workload. It is not a before/after
decode benchmark, a statistical performance study, or a Metal comparison.
Both runs use the new decode kernels. OS file-cache state was not reset, and
different prefill arithmetic can change subsequent expert traffic.

```sh
DS4_ASAHI_SERIAL_PREFILL=1 ./ds4-bench-asahi \
  --model gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf \
  --prompt-file asahi/streaming-workload.txt --ssd-streaming-cache-experts 16GB \
  --ctx-start 32 --ctx-max 32 --ctx-alloc 256 --gen-tokens 8 \
  --teacher-forced-decode --warmup-runs 0 --csv asahi/parity-serial.csv
# Run the same command without DS4_ASAHI_SERIAL_PREFILL, writing parity-batched.csv.
```

Remaining differences include Metal's SIMD-group matrix implementation and
larger prefill tiles/chunks, additional Metal-specific fusion specializations,
and backend-specific command scheduling. Asahi's native matrix tiles are
register/SIMD kernels, not a port of Metal's matrix-instruction path. Full
performance, quality and numerical parity remain unproven.

Reproduction logs for this revision are `parity-all-tests.log`,
`parity-final-operators.log`, `parity-prefill-chunks.log`, and
`parity-session.log`. Generated logs and benchmark CSV files are ignored by Git.

## Earlier Metal algorithm port (2026-11-16)

Full parity is **not established**. Decode now uses FP32 activation inputs for
Q8/IQ2/Q2 matrices, vector F16/F32 projections, multi-group RMS, six-expert
IQ2 gate/up and fused Q2 down/sum, split-K vector FlashAttention with FP16
Q/K/V and fused inverse RoPE, two command arenas, and route-hotness-based
whole-expert replacement. These are implemented paths, not feature flags.
Gate/up now runs ready expert slots during missing-weight reads; its masked
launches retain the existing single, ordered six-expert down reduction.

Still outstanding: matrix-based prefill; additional Q/KV/compressor dispatch
fusion; comparison of whole-model logits and routing against an actual Metal
run; and Metal-specific scheduling/placement tuning beyond the ports above.
Prefill remains token-by-token. The native backend still supports only the
fixed Flash IQ2_XXS gate/up + Q2_K down checkpoint described above. Metal and
CUDA were not executed on this Linux host. No full-parity or hardware-limit
claim follows from these results.

Independent tests pass for FP32-input matrix math (including fractional inputs,
row tails, 32,768-column matrices, grouped projections, SwiGLU and six-expert
fusion), weighted/in-place multi-row RMS, and FP16-input attention against
FP64 reference arithmetic. FlashAttention covers 1–4,228 keys, wrapped raw
rings, masked compressed rows, sinks and 1/2/4 SIMD-group reductions; its
maximum absolute oracle error was 6.17e-7. Fused inverse RoPE is bit-exact to
separate merge and RoPE. Cache tests verify whole-triple eviction, reuse,
hotness retention and decay. Runtime tests exercise arena rollover and
queued-weight protection. Live session tests pass exact checkpoint/prefix
replay and reproducible sampling. Asahi checkpoint version is now
`0xa5000002`; old numerical-contract checkpoints are rejected.

The original strict CPU comparison and original native logit hashes are kept
as diagnostics, without relaxed tolerances or replacement hashes. CPU Q8
activation conversion and the original FP32 attention contract differ from
the new Metal-style path; neither diagnostic can substitute for Metal logits.

### Strict CPU diagnostic

`parity-port-cpu.log` still reports **FAIL** at the original thresholds
(relative L2 <= 1e-5 and max absolute error <= 1e-4). Teacher-forced results:

| Step | Relative L2 | Max absolute | KL | CPU / Asahi top-1 |
|---|---:|---:|---:|---|
| 0 | 0.0787901 | 2.01781 | 0.00688038 | 11111 / 11111 |
| 1 | 0.0725855 | 2.47272 | 0.0178557 | 16 / 16 |
| 2 | 0.102592 | 2.73913 | 0.0187120 | 983 / 983 |
| 3 | 0.0714747 | 1.93880 | 0.0105356 | 344 / 344 |

Matching these four top-1 IDs does not validate logits or general model
quality. Deliberate matrix/attention contract differences mean this is not a
Metal parity test; it also does not rule out remaining implementation errors.

### 256-token throughput

#### Ready-expert overlap at 32 GiB

An isolated before/after run of the same 256-token teacher-forced workload,
16-token prompt and context allocation 512 uses the user's 32 GiB weight-cache
budget. Both runs enable normal profiling and have no workload warm-up.
The OS file cache was not flushed; this is one paired measurement, not a
statistical performance guarantee.

| Metric | Before overlap | Ready gate/up overlap |
|---|---:|---:|
| Decode tokens/s | 3.33 | **3.67** |
| Prefill tokens/s, 16 tokens | 2.68 | 3.12 |
| Forward wall time, ms/token | 300.5 | 272.3 |
| Firmware GPU command time, ms/token | 170.8 | 162.4 |
| Submit / blocked completion, ms/token | 169.4 | 140.5 |
| Exposed read completion, ms/token | 115.5 | 116.0 |
| Requested weight reads, MiB/token | 290.435 | 290.435 |
| GPU submissions/token | 80.72 | 80.38 |

Decode throughput improved about 10%. Device time overlaps host and I/O work;
these timing columns are not additive. Requested read bytes match at every
decode position. An average 25.37 of 43 layers launch ready gate/up slots
before waiting, covering 113.18 expert slots per token. The down projection
waits for all six inputs and weights, as does the relevant Metal Flash split
path (`ds4_metal.m`, `use_stream_expert_split_deferred`, around line 42440).
An earlier claim that Metal split this down projection was incorrect. Metal
also applies a split-worthwhile threshold (at least three missing experts);
native currently splits whenever both ready and pending slots exist.

All 129,280 logits at frontier 16 match the saved pre-change native binary
bit for bit. The operator test also checks all 64 gate/up partitions, skipped
outputs and null skipped-weight pointers, followed by a bit-exact down sum.
These are native scheduling equivalence checks, not Metal numerical parity.
Runtime, graph, legacy matrix, FP32 math, FlashAttention, cache and preload
tests pass. The live session test passes exact checkpoint replay, prefix
reuse, sampling and invalidation replay (`overlap-session.log`). Historical
CPU and native-hash expectations remain unchanged.

Artifacts: `overlap-before-32gb.{csv,log,stdout}`,
`overlap-after-32gb.{csv,log,stdout}`, `overlap-tests.log`,
`baseline/overlap-before/logits/` and `overlap-after-logits/`.
The before binary is retained under `baseline/overlap-before/`.

```sh
mkdir -p asahi/overlap-after-logits
DS4_ASAHI_PROFILE=1 ./ds4-bench-asahi -m ds4flash.gguf \
  --prompt-file asahi/streaming-workload.txt \
  --ctx-start 16 --ctx-max 16 --ctx-alloc 512 --gen-tokens 256 \
  --teacher-forced-decode --warmup-runs 0 \
  --ssd-streaming-cache-experts 32GB \
  --dump-frontier-logits-dir asahi/overlap-after-logits \
  --csv asahi/overlap-after-32gb.csv
```

#### Bottleneck diagnostic after ready-expert overlap

The normal 32 GiB run's 272.318 ms/token is partitioned by host timers into
140.451 ms submitting/waiting for GPU commands, 115.972 ms of exposed read
completion handling/wait, 13.654 ms of cache management and 2.241 ms of other
host work. Firmware GPU command time is separately 162.398 ms and overlaps
those host intervals. There are 2,023.50 operator dispatches in 80.38 GPU
submissions per token, including 636 Q8 matrix tiles, 254 small projections,
217 RMS and 96.66 RMS/RoPE dispatches. Every dispatch currently emits a full
CDM barrier. A submission count is not an operator count.

Fresh operator diagnostic: `bottleneck-ops-32gb.{log,csv,stdout}`, same prompt,
cache and context, 16 prefill tokens and eight teacher-forced decode tokens,
using `DS4_ASAHI_PROFILE=ops` and `--gen-tokens 8`. This deliberately disables
batching to attribute firmware timestamps to operators. It measured 833.1 ms
wall and 371.1 ms GPU command time per decode token, so its absolute operator
times and proportions cannot be substituted for a batched execution trace.
Its ranking identifies these candidates for controlled kernel benchmarks:

| Operator family | Diagnostic GPU ms/token | Share of diagnostic GPU time |
|---|---:|---:|
| Routed IQ2 gate/up/SwiGLU | 150.66 | 40.6% |
| Ordinary Q8 projections | 66.03 | 17.8% |
| Routed Q2 down/sum | 43.50 | 11.7% |
| Small F16/F32 projections | 28.06 | 7.6% |
| Grouped Q8 projections | 19.28 | 5.2% |
| Shared Q8 gate/up/SwiGLU | 8.21 | 2.2% |
| Flash attention plus merge | 21.81 | 5.9% |
| HC coefficient split | 13.55 | 3.7% |
| RMS plus RMS/RoPE | 8.39 | 2.3% |

Matrix families account for 85.1% of diagnostic GPU time. RMS is no longer
the primary kernel target. Source differences still needing investigation:

- IQ2 native uses a 256 KiB expanded signed global lookup table; Metal uses
  a compact 2,176-byte threadgroup grid/sign table and explicitly retains
  each activation block across rows and paired projections. Source similarity
  does not establish equivalent generated loads, occupancy or throughput.
- The native compiler forces exact FP instructions and disables constant
  promotion for this execution path. Compensated `model_exp` remains in
  SwiGLU, routing and HC. Metal defaults to fast math unless its safe-math
  diagnostic is selected. Numerical validation is required before changes.
- Matrix tiling still shares the old assembler scratch limits and a
  4,096-row cap. Q/KV/compressor and HC fusions present in Metal are absent;
  full per-dispatch barriers and router readback boundaries remain.
- Weight requests average 290.435 MiB/token. A 3–4x throughput increase with
  unchanged misses requires roughly 3.1–4.2 GiB/s of requested weight delivery
  and much less exposed waiting. Requested bytes are not physical SSD bytes;
  these data do not establish a storage bandwidth ceiling or Metal's miss rate.

At 3.67 tokens/s, a 3–4x gain means approximately 11–15 tokens/s, or 68–91 ms
per token. It requires removing 181–204 ms from the present forward critical
path. Improving just matrix kernels while leaving weight delivery unchanged,
or just hiding reads while leaving GPU execution unchanged, is insufficient.
Matrix-based prefill is also missing but does not explain this decode gap.
No matched Metal execution trace is available on this host, so individual
source differences do not yet have measured speedup factors.

#### Prior algorithm port at 40 GiB

Same fixed teacher-forced workload and 40 GiB startup-preloaded cache as the
historical comparison below. No workload warm-up. Preliminary complete-port
run (`parity-port-40gb.*`): **3.64 decode tokens/s**, 153.4 ms of firmware GPU
command time per token and 101.6 ms of exposed read completion, compared with
the historical **2.30 tokens/s**, 347.7 ms and 98.7 ms. Device time overlaps
host/I/O timings and is not additive. The OS file cache was not flushed.
A compiler build overlapped the tail of this preliminary run; a final isolated
run is recorded separately below. These are software implementation results.

Final isolated run (`verified-port-40gb.{csv,log,stdout}`), after all builds
and other model processes completed:

| Metric | Earlier native path | Final port |
|---|---:|---:|
| Decode tokens/s, 256 teacher-forced tokens | 2.30 | **3.74** |
| Prefill tokens/s, 16 tokens | see historical run | 2.89 |
| Forward wall time, ms/token | 435.1 | 267.3 |
| Firmware GPU command time, ms/token | 347.7 | 152.0 |
| Exposed read completion, ms/token | 98.7 | 96.6 |
| Submit / blocked completion, ms/token | 323.0 | 155.7 |
| Cache management, ms/token | 10.2 | 12.6 |
| GPU submissions/token | 74.5 | 70.0 |

Startup reports 39.998 / 40.000 GiB allocated before measurement. Throughput
improved about 63%; device command time fell about 56%. The fixed input token
stream is the same, but changed arithmetic can change expert routes, so this
is not evidence of identical model outputs. Device time is overlapping work,
not an additive wall-time category. The 10 tokens/s target remains unmet.

```sh
mkdir -p asahi/metal-parity-native
DS4_ASAHI_PROFILE=1 ./ds4-bench-asahi -m ds4flash.gguf \
  --prompt-file asahi/streaming-workload.txt \
  --ctx-start 16 --ctx-max 16 --ctx-alloc 512 --gen-tokens 256 \
  --teacher-forced-decode --warmup-runs 0 \
  --ssd-streaming-cache-experts 40GB \
  --dump-frontier-logits-dir asahi/metal-parity-native \
  --csv asahi/verified-port-40gb.csv
```

The native fixture `metal-parity-native/frontier_000016.logits.json` contains
129,280 finite logits (top-1 ID 455). `compare_metal_logits.py` requires a
matching **Metal-produced** dump, validates model/backend/frontier/context
metadata, and checks relative L2 <= 1e-5, maximum absolute error <= 1e-4 and
matching top-1 by default. It also reports KL. No Metal fixture was available,
so this comparison has **not** passed or been run. Its four validator tests
pass, including rejection of nonfinite values and mismatched metadata.

The unchanged historical native regression fails at frontier 1: expected
`89273fbf7bfcdae7`, current `c44f659f71d0aee0`. This is recorded in
`parity-port-legacy-regression.log`; the expected hash was not overwritten.
The final session test also verifies rejection of version-1 Asahi KV payloads.
The ordinary CPU object builds successfully; the Metal/CUDA paths were not
edited by this port.

The intermediate matrix/RMS/expert-only run (`metal-port-40gb.*`) measured
2.69 tokens/s, 234.6 ms device time and 115.5 ms exposed reads. It predates
the vector F16/F32 projection, flash-attention, arena and cache changes.

## Historical optimization results (before the FP32/attention port)

### Full startup preload and independent mixed-topic workload

Asahi now fills its configured cache **before inference** from the same
calibrated Flash expert ranking used by Metal (`ds4_streaming_hotlist.inc`).
Dense matrices and embedding/routing tables remain resident; the remaining
capacity holds the highest-ranked expert gate/up/down triples. All startup
reads finish before the engine is returned. No measured-text replay is used.
The configured byte budget is a total weight-cache budget, including dense
weights; it is not an expert-only budget.

The new workload is `streaming-workload.txt`: mixed-topic, multilingual text,
16 prompt tokens followed by **256 teacher-forced decode evaluations**, with
context allocation 512. This exercises the normal token-forward graph with
fixed input tokens rather than repeatedly generating the same short answer.

| Measurement | 16 GiB budget | 40 GiB budget |
|---|---:|---:|
| Actual cache loaded at startup, GiB | 15.997 | **39.998** |
| Pinned dense/table weights, GiB | 8.193 | 8.193 |
| Complete ranked experts preloaded | 1,184 | **4,825** |
| Startup preload time, excluded from throughput | 3.681 s | 17.189 s |
| Decode tokens/s | **1.79** | **2.30** |
| Prefill tokens/s | 1.68 | 2.08 |
| Requested weight reads during decode, MiB/token | 663.5 | 183.4 |
| New weight allocations during decode | 0 | 0 |
| Actual unique routed layer/expert pairs | 7,683 / 11,008 | 7,683 / 11,008 |

The 40 GiB cache improves throughput by approximately **28%** on this
workload. Its unused startup capacity is below one complete expert's size.
All 272 forwards retain at least 39.99 GiB allocated, and none allocates a new
weight buffer. The 16 GiB run allocates one extra buffer from its small
remaining capacity during initial prefill; decode reuses existing buffers.
The workload does not execute every expert: coverage counts actual routes,
not preloaded weights. Sparse routing selects six of 256 experts per layer.

Mean decode forward timing, ms/token:

| Host wall-time category | 16 GiB | 40 GiB |
|---|---:|---:|
| Submission and blocked GPU completion | 309.2 | 323.0 |
| Cache management, excluding nested waits | 14.3 | 10.2 |
| Exposed read completion | 232.7 | 98.7 |
| Other host work | 2.9 | 3.2 |
| **Forward wall time** | **559.1** | **435.1** |

Firmware device command time is 361.1 / 347.7 ms/token, respectively. It
overlaps host/I/O work and is not additive to the table. The 40 GiB run
averages 74.5 actual GPU submissions per decode forward. The current GPU
execution time is a software measurement, **not a hardware performance
limit**. The 10 tokens/s target remains unmet.

```sh
DS4_ASAHI_PROFILE=1 DS4_ASAHI_COVERAGE=1 ./ds4-bench-asahi \
  -m gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf \
  --prompt-file asahi/streaming-workload.txt \
  --ctx-start 16 --ctx-max 16 --ctx-alloc 512 --gen-tokens 256 \
  --teacher-forced-decode --warmup-runs 0 \
  --ssd-streaming-cache-experts 40GB --csv asahi/preloaded-40gb.csv
```

Logs: `preloaded-40gb.{csv,log}` and `preloaded-16gb.{csv,log}`. The OS file
cache was not flushed; file read bytes are not physical SSD bytes. The 40 GiB
run's minimum observed system MemAvailable was 1.565 GiB. Startup logs in
these runs report the built-in ranking's 6,436 entries. The final loader also
appends unseen pairs as lowest-priority fallbacks, so short custom rankings
cannot leave capacity unused; this does not change the selected prefixes or
math of these measurements.

Runtime tests cover atomic preload admission, production tile matching,
resident subrange reads and eviction protection. The complete 12-frontier
regression still passes: 1,551,360 logits match the original native engine
bit-for-bit. Hotlist parser/planning tests pass. CPU numerical parity remains
unresolved as documented below.

### Remaining software differences from Metal on the same hardware

The native backend has cooperative reductions and several fusions, but it
does not yet implement Metal's complete optimized algorithms:

- **Matrix arithmetic and thread layout:** native IQ2/Q2 use packed int8
  activations and per-block reductions preserving the original native
  accumulation order. Metal's IQ2 implementation consumes FP32 activations,
  distributes work differently and performs final SIMD reductions, with
  IQ2 lookup tables in threadgroup memory (`metal/moe.metal:3137`). Native
  small matrices preserve eight FMA chains using inner-loop shuffles, and
  repeat those chains across the SIMD group (`asahi/graph.cl:82`). These
  are different algorithms, not a direct port of Metal's tuned kernels.
- **Normalization:** native RMS uses one 32-thread SIMD group per row and
  compensated arithmetic. Metal uses vector loads, multiple SIMD groups and
  threadgroup reductions (`metal/norm.metal:20`). Native normalization is
  cooperative, but wide rows still have little parallelism.
- **Multi-expert fusion:** Metal has six-slot IQ2 gate/up/SwiGLU and Q2
  down-plus-sum-six kernels, selected specifically for streaming IQ2/Q2
  one-token decode (`ds4_metal.m:41037`). Native still launches each routed
  expert's pair and down operation separately, writes six outputs, then
  combines them with HC postprocessing. It also retains separate activation
  quantization operations absent from Metal's FP32-input path.
- **Command execution:** native batches commands, but retains one in-flight
  command arena and a full CDM barrier between dependent dispatches. Metal
  has more developed command/encoder scheduling and specialized grouped
  dispatches. Barrier narrowing or concurrent arenas need explicit lifetime
  and coherency validation; no arbitrary barrier removal has been applied.
- **Cache policy:** startup now uses Metal's ranking, but native eviction is
  still allocation-size-compatible LRU of individual weight ranges. Metal
  additionally tracks route hotness/frequency and expert-level cache entries.
  This is a remaining source of avoidable streaming traffic, though a 40 GiB
  cache cannot keep the entire 80.76 GiB model resident.
- **Attention and prefill:** native attention still separates score, softmax
  and value; its softmax loops serially over keys for each head. Metal has
  flash-attention and additional Q/KV normalization/RoPE/quantization/store
  fusion (`metal/norm.metal:255`). Native prefill is token-by-token instead
  of layer-major GEMM. Prefill improvements should not be counted as decode
  speedups. M5-only Metal paths are not the target for this M1 comparison.

An additional `DS4_ASAHI_PROFILE=ops` run on the same mixed-topic text, frontier
16 and three teacher-forced decode steps, points first to small/dense
matrices, IQ2/Q2 expert matrices and RMS normalization. **This diagnostic
disables batching:** its isolated device total is 836.6 ms/token, so it cannot
be substituted for the normal 347.7 ms/token measurement or used to promise
individual speedups. Logs: `preloaded-ops.{csv,log}`. Attention is a smaller
cost at this short context. The first porting priorities are the matrix/RMS
algorithms and multi-expert fusion, followed by scheduling and cache policy.
Changes to accumulation order need numerical validation; preserving the old
native bit pattern is not equivalent to matching Metal.

### Historical repeated-trajectory warm-cache diagnostic

This earlier diagnostic used **two untimed complete workload replays**
(`--warmup-runs 2`). It is a best-case repeated-trajectory result, not the
current default or a general streaming benchmark. Session invalidation forces KV and logits to be
recomputed each pass while preserving the engine's GPU weight cache. Only the
final pass emits CSV rows. Other backends keep their zero-warm-up default.

Same five-token prompt, 12 decode evaluations and context allocation 128:

| Measurement, after warm-up | 16 GiB budget | 40 GiB budget |
|---|---:|---:|
| Decode tokens/s | **2.05** | **2.89** |
| Steady decode tokens/s, last 11 evaluations | 2.07 | 2.90 |
| Prefill tokens/s | 1.77 | 2.88 |
| Actual resident cache, GiB | 16.00 | 19.62 |
| New weight allocations during measurement | 0 | 0 |
| Cache misses / evictions, entire measured pass | 4,777 / 4,777 | **0 / 0** |
| Requested reads, entire measured pass, GiB | 10.356 | **0** |

The larger budget improves warmed decode by approximately **41%**. The
19.62 GiB working set fits completely within the 40 GiB ceiling. Allocating
the remaining space to unused weights would not improve this repeated
workload. In the 16 GiB case, all buffers are already allocated, but the
working set exceeds capacity and streaming continues. The second untimed
pass and measured pass have identical read/miss/eviction counts at each
budget; the 40 GiB case has zero reads and misses in both passes.

Mean measured decode forward timing, ms/token:

| Host wall-time category | 16 GiB budget | 40 GiB budget |
|---|---:|---:|
| GPU submission and blocked completion wait | 286.0 | 341.2 |
| Cache management, excluding nested waits | 9.7 | 0.7 |
| Exposed read completion | 187.4 | 0.0 |
| Other host work | 2.0 | 2.1 |
| **Forward wall time** | **485.0** | **344.1** |

Device command time is 329.5 / 328.5 ms respectively; it overlaps the host
categories and must not be added to them. Submission/wait consumes more of
the host timer when there is no I/O work running concurrently. With the
40 GiB budget, weight I/O is eliminated for this workload, exposing GPU
execution as the main remaining cost. **10 tokens/s remains unmet.**

Both cache sizes replayed all 17 forwards on every pass, with identical
generated text. The second warm-up and measured passes allocate no new weight
buffers. Each CSV contains exactly one result row, excluding warm-up. The
session test additionally checks that invalidation/replay reproduces all
logits bit-for-bit before and after one decode step. These checks do not
resolve the existing strict CPU-parity failure described below.

```sh
DS4_ASAHI_PROFILE=1 ./ds4-bench-asahi \
  -m gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf \
  --prompt-file asahi/smoke-prompt.txt \
  --ctx-start 5 --ctx-max 5 --ctx-alloc 128 --gen-tokens 12 \
  --warmup-runs 2 --ssd-streaming-cache-experts 40GB --show-output \
  --csv asahi/warm-40gb.csv
```

Logs: `warm-40gb.{csv,log}` and `warm-16gb.{csv,log}`. Per-forward profiles
following `measurement begin` support the measurements above; the final
runtime footer includes warm-up. The OS file cache was not flushed. This is
an explicitly warmed, repeated-trajectory benchmark; new prompts can select
different experts and incur new reads even with the same cache budget.

### Historical demand-filled 40 GiB cache follow-up

Repeated the five-token prompt / 12-decode benchmark with an explicit 40 GiB
cache, then a fresh 16 GiB control using the same executable. An initial
attempt exposed a silent half-available-memory cap that reduced the requested
budget to 20.14 GiB. The cap now applies only to the automatic default;
explicit budgets are honored and allocated on demand. The capped attempt is
retained separately as `bench-40gb-capped.*` and is not the 40 GiB result.

| Measurement | 16 GiB control | 40 GiB budget |
|---|---:|---:|
| Decode tokens/s | 1.80 | 1.53 |
| Steady decode tokens/s, last 11 evaluations | 1.84 | 1.54 |
| Prefill tokens/s | 0.90 | 0.86 |
| Actual cache allocation at completion, GiB | 16.00 | 19.62 |
| Cache evictions / reused allocations | 1,772 / 1,772 | 0 / 0 |
| New GPU weight allocations | 5,516 | 7,192 |
| Requested weight reads, GiB | 19.832 | 19.621 |

Both generated the same text as below. The larger budget was about 15% slower
in this short run: exposed read completion fell from 158.8 to 97.4 ms/token,
but cache management rose from 83.2 to 211.1 ms/token. Submission/blocked wait
also rose from 309.4 to 342.2 ms/token. Continued buffer allocation/binding
instead of reuse is consistent with the cache-management increase; this timer
does not isolate allocation from every other cache operation. The 40 GiB run
never filled its budget, so this is not a warmed, fully populated 40 GiB cache
benchmark and does not establish its benefit on longer generations.

Logs: `bench-40gb.{csv,log}` and `bench-16gb-control.{csv,log}`. Use the command
below with `--ssd-streaming-cache-experts 40GB` to reproduce. The OS file cache
was not flushed. The budget-policy change built without compiler warnings;
both live runs completed successfully. GPU kernels were unchanged.

### Original matched optimization comparison

Matched runs use the same model, five-token prompt, 12 decode evaluations,
context allocation 128 and 16 GiB weight cache. The original native executable
was retained for comparison. The OS file cache was not flushed; these are
short-context smoke measurements, not cold-SSD or long-context guarantees.

| Measurement | Original native engine | Optimized native engine |
|---|---:|---:|
| Prefill tokens/s | 0.18 | 0.92 |
| Decode tokens/s | 0.27 | **1.83** |
| Steady decode tokens/s, last 11 evaluations | 0.27 | 1.88 |
| First decode evaluation, ms | 3,773.149 | 693.765 |
| GPU submissions, entire prompt + decode | 89,053 | 2,931 |
| Requested weight reads, GiB | 19.825 | 19.832 |

Decode is approximately **6.8 times faster** in this comparison. Both generate
` Paris. It is known for the Eiffel Tower,`. The optimized run has 1,772 cache
evictions, all served by reusing existing GEM allocations, after initial cache
population. Requested bytes are file reads, not measured physical SSD traffic.
Logs: `baseline/matched.{csv,log}` and `final-bench.{csv,log}`.

```sh
DS4_ASAHI_PROFILE=1 ./ds4-bench-asahi \
  -m gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf \
  --prompt-file asahi/smoke-prompt.txt \
  --ctx-start 5 --ctx-max 5 --ctx-alloc 128 --gen-tokens 12 \
  --warmup-runs 0 --ssd-streaming-cache-experts 16GB --show-output \
  --csv asahi/final-bench.csv
```

Implemented optimizations follow applicable Metal patterns in
`metal/norm.metal`, `metal/dense.metal`, `metal/moe.metal` and the command
batching in `ds4_metal.m`, while preserving the original native numerical path:

- Cooperative SIMD reductions for normalization, quantization, routing,
  matrices, attention/index scores, sparse selection and greedy argmax.
- Vectorized quantized matrix loads, packed int8 activations, expanded signed
  IQ2 tables and no global partial-dot scratch in production matrix kernels.
- Fused gate/up/SwiGLU/route weight, RMS/RoPE and expert sum/HC postprocessing;
  grouped attention output projections and shared activation quantization.
- Bounded command batching with stable arguments and queued-weight lifetime
  protection, including the sampling sort network.
- Hashed weight lookup and reusable GPU allocations. Buffered asynchronous
  reads overlap submitted compute; cached experts execute while misses load,
  retaining the original output accumulation order.
- All six experts for each of the first three token-ID-routed layers are
  prefetched before embedding: 54 gate/up/down ranges. Learned-router reads
  start once GPU-selected IDs are available. Dense weights prefetch one layer
  ahead. Router probabilities and weights remain GPU calculations.

The matrix implementation uses eight lanes per output row and four rows per
SIMD group. A full-SIMD-per-row matrix alternative was measured, found slower
on this M1 Max and reverted. Low-level control enables explicit command and
buffer scheduling here; this work does not demonstrate a hardware capability
unavailable through Metal. Full CDM dependency barriers are retained.

Mean decode forward timing, positions 5–16, excluding prefill:

| Host wall-time category | ms/token |
|---|---:|
| GPU submission and blocked completion wait | 309.5 |
| Weight-cache management, excluding nested waits | 86.7 |
| Exposed read completion | 145.6 |
| Other host work | 2.3 |
| **Forward wall time** | **544.0** |

Firmware command timestamps measure **345.1 ms/token** of device command time.
That time overlaps host/I/O work and is **not additive** to this table. Decode
averages 131.9 submissions and 586.1 MiB of requested reads per forward.
Sampling and profile logging after the forward are outside its timer. Exposed
read time is completion handling and waiting, not an isolated SSD bandwidth
measurement. The older aggregate `IO wait` footer in the recorded log counted
only matrix-path completions; the per-forward profile above includes all
completions. The footer accounting has since been corrected and renamed
`read completion`, without changing the compiled shader bytes.

Verification of the optimized implementation:

- Runtime, operator, cooperative/grouped/fused matrix and session tests pass.
  Matrix tests compare bit-for-bit with independent original native kernels.
  Tests cover queued-weight eviction protection, arena rollover, routing ties,
  masked attention, sparse selection and GPU KV save/restore.
- All 129,280 logits at each of 12 prompt frontiers are bit-exact to the
  original native implementation: **1,551,360 logits**. A persistent regression
  test protects this result on the named checkpoint.
- Strict CPU parity still fails with the same four errors in the table below.
  Native regression agreement does not establish CPU/Metal quality parity.
- Native build completes without warnings. Metal and CUDA were not executed
  on this Linux machine.

**The 10 tokens/s target remains unmet, and not every Metal optimization has
been ported.** Prefill is still token-by-token, attention still has separate
score/softmax/value kernels, and specialized long-context flash-attention and
M5 concurrent-FFN paths remain unimplemented. Whole-model long-context/quality
validation and the existing CPU numerical drift remain outstanding.

## Execution coverage

The native graph runs embedding, all projections, HC/Sinkhorn, RMSNorm,
activation quantization, RoPE, raw KV storage, compressor state/pooling,
compressed KV, sparse indexer, attention/sinks, routing/top-six, shared and
routed experts, output projection and sampling on the GPU. SSD scheduling,
tokenization, command submission and output/checkpoint I/O remain on the host.
There is no normal-inference CPU operator fallback. The older hybrid hooks
were removed from the CPU math functions.

The executable links libdrm, liburing, libm and libc. It does not link Vulkan,
OpenCL, Metal or the offline Mesa compiler.

## Original validation checks

- Native Q8 matrix test: signed weights, float/quantized inputs, 4,129 × 4,096
  rows/columns, tiling, cache reuse/eviction and range rejection. Maximum
  absolute error against the double reference: `1.52264965e-6`.
- GPU operator test: RMS, quantization, argmax, masked attention with a wrapped
  raw ring, learned sinks, sparse top-512 selection from 1,025 rows, indexer
  Hadamard/FP4, ratio-4 compressor pooling/rolling, biased expert routing, and
  stable GPU sampling sort.
- Synthetic attention maximum absolute error: `1.59376918e-7`.
- RoPE positions 1, 16, 256, 4,096 and 65,536: maximum absolute errors below
  `1.14e-7` on the test vector. Range reduction replaced native trigonometric
  instructions, which had lost phase accuracy at longer positions.
- GPU exponentiation vs host `expf`, 65,536 inputs in [-80, 0]: 35 values differ,
  maximum relative error `1.15940082e-7`. Paired-FP32 range reduction avoids
  larger approximation errors without requiring native FP64.
- Normal 21-token chat prompt `What is 2+2? Answer only the number.`,
  `--nothink --temp 0`: returned **4** and stopped normally on the full GPU graph.
- Live native session: exact prefix reuse, reproducible seeded GPU sampling,
  greedy exclusion, and bit-exact continuation after disk KV save/restore.
- CPU-only engine builds; existing session-state and Linux memory regression
  tests pass. Native builds complete without compiler warnings.

## Strict CPU parity: failing

Raw prompt: `The capital of France is`. CPU layer-major prefill versus native
GPU token prefill, followed by three teacher-forced decode steps. All 129,280
logits are compared at each point:

| Step | Relative L2 | Max absolute | KL(CPU || GPU) | CPU / GPU top token |
|---|---:|---:|---:|---|
| 0 | 0.05021084 | 1.48731184 | 0.00909767 | 11111 / 11111 |
| 1 | 0.04900113 | 1.39174652 | 0.00491611 | 16 / 16 |
| 2 | 0.05180216 | 1.61474323 | 0.00957243 | 983 / 983 |
| 3 | 0.06954850 | 1.86436081 | 0.02727812 | 344 / 344 |

The four next-token choices match, but the existing strict test **fails**;
its `1e-5` relative / `1e-4` absolute thresholds were not relaxed. The prior
hybrid implementation's bit-identical logits do not apply to this GPU graph.

Numerical tracing found that tiny attention differences are amplified by
activation quantization. For example, one same-input layer comparison showed
attention maximum error `4.76837e-7`, followed by 32 changed Q8 bins out of
32,768; another showed `9.53674e-7` followed by 60 changed bins. This is an
identified source of drift, not proof that every remaining difference has
been accounted for. Broader quality and long-context model validation remain
outstanding. The synthetic long-position RoPE and sparse-indexer tests are
not a full long-context model evaluation.

The original parity run used an 8 GiB weight cache: 42,002 GPU submissions, 14,720
matrix tiles, 14,835 evictions, 68.479 GiB requested weight reads. It exercised
SSD streaming and eviction, not full-model residency.

## Historical throughput before optimization

Command:

```sh
./ds4-bench-asahi \
  -m gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf \
  --prompt-file asahi/smoke-prompt.txt \
  --ctx-start 5 --ctx-max 5 --ctx-alloc 128 --gen-tokens 8 \
  --ssd-streaming-cache-experts 16GB --csv asahi/graph-bench.csv
```

- Prefill, 5 tokens: **0.14 tokens/s**.
- Decode, 8 evaluations: **0.23 tokens/s**.
- First decode evaluation: **3,774.678 ms**.
- Remaining 7 evaluations: **0.23 tokens/s**.
- GPU submission/wait time across prefill + decode: 45.049 s.
- Requested weight reads: 17.756 GiB; 808 cache evictions.
- GPU graph allocation at context 128: 26.97 MiB, plus 8 MiB coefficients,
  runtime buffers/code and the bounded weight cache.

The OS file cache was not flushed. Requested reads are not physical SSD
traffic. The benchmark CSV's `kvcache_bytes=0` means no snapshot was needed
for this single frontier; it does not mean there was no KV allocation.

**The 10 tokens/s target has not been met.** That baseline submitted/waited for
individual operators and uses correctness-oriented native matrix kernels.
It was slower than the earlier hybrid smoke benchmark; the measurements have
different prompt/generation lengths and should not be treated as a controlled
speed comparison. See the current optimization results above for batching and
matrix-kernel improvements.

Metal and CUDA execution were not tested on this Linux machine. The native
changes are isolated from their implementations.

## Historical decode attribution before optimization

Repeated the throughput command above with `DS4_ASAHI_PROFILE=1`, recording
`asahi/decode-profile.log` and `asahi/decode-profile.csv`. Same model, prompt,
16 GiB cache and eight decode evaluations. No math or scheduling changes were
made for this measurement. Decode was **0.30 tokens/s**, compared with the
earlier 0.23; this is a separate run, not an optimization speedup. The OS cache
was not flushed and physical SSD traffic was not measured.

Mean per decode forward, positions 5–12 (prefill excluded):

| Timed work | ms/token | Share of forward wall time |
|---|---:|---:|
| Matrix operations: Q8 + IQ2 + Q2 + small matrices | 1,276.0 | 38.6% |
| RMS normalization | 789.8 | 23.9% |
| Weight-cache management, excluding read completion | 598.2 | 18.1% |
| Activation quantization | 313.3 | 9.5% |
| Remaining GPU submission/completion | 274.4 | 8.3% |
| Exposed read completion handling | 41.3 | 1.2% |
| Remaining host work | 12.6 | 0.4% |
| **Total** | **3,305.8** | **100%** |

The GPU rows include ioctl submission, device scheduling/execution and host
completion wait. They do not isolate GPU execution or measure how much batching
alone would save. Cache management includes linear lookup/LRU scans, GEM
allocation/binding, eviction/unmapping and read submission. Read completion
includes waiting, partial-read handling and file-cache advice, and excludes
I/O hidden behind other work. Sampling and profile-log printing are outside
the forward timer.

Average submissions: **5,234 per forward**, each followed by an immediate CPU
wait. Matrix tiles account for 1,840 submissions; activation quantization for
1,420. Requested weight reads averaged 613.4 MiB/forward with 276.1 cache misses.
Attention score + softmax + value accounted for only **23.6 ms/forward** in
this short-context test; this does not predict long-context attention cost.

The baseline followed the intended DeepSeek model structure and GGUF
weights, but did **not** port Metal's optimized execution strategy:

- Native RMS assigns an entire row to one GPU thread, with serial compensated
  summation and normalization. Metal uses cooperative SIMD reductions
  (`metal/norm.metal`).
- Native matrix kernels write partial dot products to global scratch, then
  reduce them with serial loads. Gate and up are separate operations. Metal
  has SIMD reductions and fused gate/up/SwiGLU kernels
  (`metal/dense.metal`, `metal/moe.metal`).
- Native attention uses separate score, softmax and value kernels. Metal
  contains specialized flash-attention kernels.
- Native submits/waits per operation or matrix tile. Metal's
  `ds4_gpu_begin_commands` / `ds4_gpu_flush_commands` / `ds4_gpu_end_commands`
  batch work, with selected-expert readback boundaries for SSD streaming.
- Native activation quantization follows the CPU-reference path; Metal's
  paired IQ2 matvec implementation reads FP32 activations directly. Matching
  tensor formats alone does not imply identical numerical behavior.

These measurements motivated the cooperative reductions, native matrix
algorithms/fusions, command batching and reusable allocations reported at the
top of this document. Strict numerical parity still fails as reported above.
