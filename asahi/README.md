# Native Asahi DeepSeek V4 Flash

The Asahi backend now executes the model graph on the Apple GPU: embedding,
HC/Sinkhorn, normalization, FP32-input quantized projections, RoPE,
attention/sinks, raw and compressed KV, compressor updates, sparse indexer,
router/top-six, shared and routed experts, output projection, and sampling.
Activations and KV live in GPU allocations throughout prefill and decode.
There is no Vulkan, OpenCL, or Metal runtime dependency.

**Experimental; full Metal parity is not established.** Inference now uses
compact IQ2 tables in local memory, shared activation loads across rows and
gate/up, fused Q/KV, compressor and HC paths, and native SIMD matrix
instructions for dense and routed prefill. The runtime
supports normal Mesa shader preambles and promoted constants, four command
arenas, and dependency barriers for matrices, normalization, HC, attention,
compression, routing and copies.
Independent FP64 operator tests, GPU replay and prefill chunk-invariance tests
pass. Whole-model logits have not been validated against execution on Metal.
The strict serial-versus-matrix diagnostic can fail after KV quantization;
passing operator tests is not proof of end-to-end Metal equivalence.
See [RESULTS.md](RESULTS.md) for evidence and remaining differences.

The CPU still tokenizes text, submits GPU commands, schedules SSD reads, and
handles output/checkpoint I/O. The first three layers' expert IDs come from
immutable token-ID tables, so all three are prefetched before embedding.
Later layers return six GPU-selected IDs to schedule reads. Expert
probabilities and weights, including the first three layers, stay on the GPU.
The CPU does not calculate attention, route
scores, or update KV during normal inference. Diagnostic environment options
explicitly run CPU comparisons and must be disabled for timings.

## Build

Tested on M1 Max (G13C), 64 GiB, Asahi Linux, GCC 16.1.1. Command packets
currently target G13X (M1 Pro/Max/Ultra); other generations are rejected.
Requires the installed Asahi DRM UAPI, C compiler, Python, pkg-config,
libdrm/liburing development files, Meson, Ninja, LLVM/Clang, llvm-spirv,
SPIR-V Tools, and matching libclc (`/usr/share/clc/spirv64-mesa3d-.spv`).
LLVM 23/libclc 23 were used here.

```sh
python3 asahi/bootstrap_compiler.py
make asahi -j4
./ds4-asahi \
  --model gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf \
  --ssd-streaming-cache-experts 16GB \
  --ctx 512 --temp 0 --nothink -p 'What is 2+2? Answer only the number.' -n 8
```

The compiler bootstrap downloads a pinned, hash-checked Mesa tree and builds
only its offline compiler tools in `asahi/toolchain/`. The pinned compiler
is unmodified: shader preambles, constant promotion and normal floating-point
optimization are enabled. Bootstrap restores the upstream source when upgrading
from the earlier patched compiler. Inference uses ordinary `exp`; explicit
integer rounding preserves FP16 storage boundaries that the optimizer would
otherwise remove from register-only float/half/float conversions. The GPU program is written in OpenCL C, compiled offline to native
AGX machine code, then embedded in the executable. OpenCL is a source language
here; no OpenCL runtime is linked or invoked. `build_mma.py` assembles native
`simd_matrix_fmadd32` kernels because the pinned Mesa compiler does not expose
that instruction. They use 64-row × 32-token × 32-K tiles, four SIMD groups,
shared half operands and float accumulators. The fused IQ2 matrix reuses each
activation tile across gate/up, applies SwiGLU and route weights, and rounds
the intermediate to half before Q2 down. Matrix and attention ports live in `metal_matvec.clh` and
`metal_attention.clh`, included by `graph.cl`. The handwritten native kernels
built by `build_kernels.py` remain a diagnostic reference for the old
quantized-activation contract. The new inference math uses independent
dequantization and FP64 dot/softmax oracles.

`ds4-asahi` defaults to `--backend asahi`; omit `-p` for interactive use.
`make asahi` also builds `ds4-bench-asahi`. Existing CPU/Metal/CUDA build targets
are preserved. `--backend cpu` remains CPU-only. There is no native Asahi server
target yet.

Startup preload completes before benchmark timing begins. No replay of the
measured text is performed by default. `--warmup-runs N` is available for an
explicit repeated-workload diagnostic: it invalidates KV between passes while
retaining cached weights, and only the final pass writes CSV/logit artifacts.
Use `--ssd-streaming-cold --warmup-runs 0` for a cold GPU-cache diagnostic.

## Memory and execution

SSD streaming is always enabled. Specify the cache in bytes, for example
`8GB` or `16GB`, not an expert count. The budget covers both dense and routed
weights. The automatic default is 24 GiB, capped at half the currently available
non-CMA memory. Explicit byte budgets are honored without this automatic cap;
buffers are allocated on demand, and the budget must leave room for other uses.
GPU activations, KV, an 8 MiB coefficient arena, runtime scratch, and
reclaimable filesystem cache are additional allocations. The 80.76 GiB model
is mapped lazily and is never copied into RAM as a whole.

Weights use a hashed cache with allocations up to 16 MiB; large matrices are
row-tiled. Actual route selections, including misses, increment expert hotness;
counts halve every 16 tokens. Replacement prefers lower hotness, then older
use, among compatible allocations. Gate/up/down ranges are evicted as a unit,
and idle GEM mappings are retained for reuse. An expert with any pending read,
explicit hold or queued GPU reference cannot be evicted. Dense startup ranges
stay resident. Selected expert reads begin before shared-expert computation;
the six routed gate/up slots then execute together, followed by one fused
Q2 down-projection/summation dispatch.
For decode, the runtime prepares all missing ranges for the six selected
experts under one cache lock. It submits gate/up reads before down reads in
the same `io_uring` batch. Cache pressure can force an earlier submission.
The per-token profile reports actual read submissions as `read_submits`.
Buffered reads use asynchronous `io_uring` workers so submission does not
perform a large cache-to-GEM copy on the scheduling thread.
Reads are ordinary buffered reads into mapped GPU allocations, not
claimed direct SSD DMA. `POSIX_FADV_DONTNEED` requests release of duplicate
file-cache pages. Reported weight bytes are requested file bytes, not physical
SSD traffic.

At startup, dense matrices and embedding/routing tables are loaded and kept
resident. Remaining capacity is filled with complete gate/up/down expert
triples from the **same Flash popularity ranking used by Metal**, in
`ds4_streaming_hotlist.inc`. All preload reads complete before the engine is
returned. Startup reports actual allocated bytes, pinned dense bytes, seeded
expert count and elapsed time. It fills the configured cache budget to within
one expert's allocation size, provided enough ranked experts and slots exist.
Small cache budgets reserve space for streamed operations instead of pinning
every byte. `--ssd-streaming-preload-experts N` limits expert preloading;
`--ssd-streaming-cold` disables startup preload.

Set `DS4_ASAHI_STREAMING_EXPERT_HOTLIST=FILE` to use a custom ranking.
`DS4_METAL_STREAMING_EXPERT_HOTLIST` is also accepted for compatibility. The
existing Metal text format is supported: ordered `layer expert hits` rows,
optionally followed by a weight column, with `#` comments. Zero-hit entries
and duplicate pairs are skipped. The first entries are the highest priority.
A short custom ranking is extended with the built-in ranking, then unseen
expert pairs, so it does not leave available cache capacity unused.
To collect a new ranking on representative calibration prompts, use
`DS4_EXPERT_HOTLIST=asahi/calibrated-hotlist.txt` and optionally
`--expert-profile asahi/calibration.json`. This existing profiling workflow now
also supports Asahi; it reads GPU route probabilities for diagnostics and
writes the ranking at engine close. Calibration text should be separate from
the measured workload, and profiling should be disabled during throughput
measurements. `DS4_ASAHI_COVERAGE=1` counts actual selected experts per layer
without probability readback; its counts exclude startup-preloaded experts.

Prefill runs layer-major using the same chunk-size policy as Metal: the
requested `--prefill-chunk`, or at most 4,096 tokens by default for Flash.
Activations are allocated for that cap; attention and sampling scratch are
shared between tokens. Above eight tokens, Q8/F16 projections and selected
experts use hardware SIMD matrices. Up to 32 occurrences of each expert share
one matrix tile. Smaller batches retain FP32 vector arithmetic, matching
Metal's distinction between vector and matrix input precision. HC matrices
apply RMS scales while staging half operands, without a normalized-row write.
All router results are read after one synchronization per layer. Raw KV,
compressor updates and causal attention advance in token order within a layer.
Only the final token of each chunk runs the LM head. `DS4_ASAHI_SERIAL_PREFILL=1`
retains the vector path for diagnostics and timing controls.

Four command arenas have disjoint arguments, pipelines, control streams and
timestamps. Sequence-based pins protect every queued weight reference. Reuse
waits for completion. Range tracking inserts barriers for read/write hazards
among matrices, normalization, HC, attention, compression, routing, fill and
copy dispatches. Strided activation ranges avoid false dependencies between
independent projections; other operators retain
conservative barriers. CPU waits remain at router readback, arena reuse, cache
pressure and chunk/decode boundaries. Cache allocations still have a 16 MiB
byte limit; FP32 matrix tiling has no 4,096-row or partial-sum scratch limit.

Normal inference consumes FP32 activations in matrix kernels; it no longer
rounds them to int8. Q8 uses four SIMD groups per two output rows; F16/F32
projections use eight groups; IQ2 and Q2 use four output rows per SIMD group.
RMS uses float4 loads and Metal's up-to-1,024-lane reduction tree, folded onto
256 physical threads. Q low-rank and KV normalization share a dispatch.
IQ2 uses two SIMD groups, four rows per group, and a shared 2,176-byte
grid/sign table. Activations are loaded once for all four rows and gate/up.
The expanded 256 KiB table is created lazily only for legacy int8 diagnostics.
Routed decode uses a six-slot masked gate/up dispatch. Splitting requires at
least three missing experts, a nonempty ready set, four decode tokens, and
minimum cache occupancy (1024 complete experts, or half the effective expert
capacity when smaller). The down projection
still accumulates all six experts in routing order before a single final
reduction, so splitting gate/up does not change arithmetic. Vector FlashAttention uses 32
split-K groups, 32-key tiles, FP16 Q/K/V conversion and FP32 accumulators, as in
Metal. Its merge dispatch also applies inverse RoPE. Raw-ring indexing and
compressed masks are consumed directly, avoiding a KV staging copy.
The existing Asahi kernel driver owns firmware, protection and scheduling.

GPU KV checkpoints support exact replay with the same context allocation and
model. Payload version `0xa5000004` rejects older Asahi checkpoints, whose KV
was produced by different matrix/attention arithmetic, as well as CPU/Metal
checkpoints. Normal
inference has no CPU operator fallback. Speculation, steering, distributed
execution and model slicing are not implemented for this backend.

Only the fixed V4 Flash layout and IQ2_XXS gate/up + Q2_K expert down tensors
are supported by the current native kernels.

## Verification

```sh
make test-asahi-runtime test-asahi-graph test-asahi-matrix test-asahi-preload
make test-asahi-metal-math test-asahi-flash test-asahi-cache test-asahi-parity
make test-asahi-mma
make asahi/bench-compressor && ./asahi/bench-compressor
make test-asahi-prefill DS4_TEST_MODEL=gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf
make test-asahi-prefill-mma DS4_TEST_MODEL=gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf
make test-asahi-session DS4_TEST_MODEL=gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf
# Historical int8-activation hashes; expected to fail after the FP32 port:
make test-asahi-regression DS4_TEST_MODEL=gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf
# Strict CPU parity diagnostic; currently expected to report FAIL:
make test-asahi-inference DS4_TEST_MODEL=gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf
```

`test-asahi-metal-math` checks FP32 matrix inputs, fused SwiGLU, grouped
projections and six-expert fusion against independent FP64 dequantized dots,
and weighted/in-place/multi-row RMS against FP64 norms. It also checks all 64
ready/missing gate partitions against the unsplit result bit for bit, including
null pointers for skipped experts and untouched output slots. It also checks
expert matrix tails through 65 tokens with repeated experts in different
slots against FP64 dots. Half-rounded SwiGLU uses a propagated FP32 dot error
bound plus one half ULP; the existing FP32 thresholds are unchanged.
`test-asahi-mma` checks 96 dense/scaled hardware matrix cases against FP64
dots of independently rounded half operands, including widths through
32,768 and row/token tails. It also checks assembler encodings.
`test-asahi-parity` checks 1–8-token dense matrices, 5,001-row matrices, dual projections/APE,
fused HC/QKV/compressor operations, and hazards across all four arenas.
`test-asahi-prefill` requires bit-identical logits across three-token versus
eight-token chunking through position 137, including ring wrap, ratio-128
compressor completion and decode continuation. `test-asahi-prefill-mma`
checks 16-versus-32-token chunks through position 160. Both keep arithmetic
modes consistent: Metal itself changes operand precision above eight tokens
and uses different HC reciprocal-square-root expressions for single rows
and batches. Set `DS4_TEST_SERIAL_PREFILL=1`
to select the stricter, currently failing vector-versus-matrix diagnostic. `test-asahi-flash` checks the FP16 attention
contract against FP64 softmax at 1–4,228 keys, including all-masked compressed
rows and large scores; fused inverse RoPE matches the separate operator within 5e-6 absolute error
under the default floating-point policy.
`test-asahi-cache` checks whole-expert eviction, route retention and decay.
The older matrix tests still compare diagnostic int8 kernels bit-for-bit
against the original handwritten implementation. Runtime tests force command-arena
rollover, cache eviction and reuse while GPU references remain queued.
The operator tests include masked attention with a wrapped raw ring, sinks,
RoPE through position 65,536, router selection, indexer QAT, selecting 512 of
1,025 compressed rows, compressor pooling/rolling, and GPU sampling sort.
The session test checks exact prefix reuse, sampling reproducibility and
bit-exact continuation after saving/restoring GPU KV.
The regression test hashes all 129,280 logits at twelve prompt frontiers
against the original native implementation on the named checkpoint. Its old hashes intentionally remain unchanged: the new arithmetic
does not match them. Do not rebaseline those hashes and call that Metal parity.

For a direct Metal comparison, export the same frontier with `ds4-bench` on
the Metal machine, using the same model path and prompt file, context 512 and
frontier 16. The native fixture and reproduction command are recorded in
[RESULTS.md](RESULTS.md). Compare the two real dumps with:

```sh
python3 asahi/compare_metal_logits.py \
  asahi/metal-parity-reference/frontier_000016.logits.json \
  asahi/metal-parity-native/frontier_000016.logits.json
python3 tests/test_asahi_metal_logits.py
```

The comparator checks finite values, matching metadata, relative L2, maximum
absolute error and top-1, and reports KL. A passing single frontier would
still not establish decode, long-context, routing or prefill parity.

`DS4_ASAHI_VERIFY_GRAPH=1` compares individual operations on identical inputs.
`DS4_ASAHI_VERIFY_LAYERS=1` additionally runs reference layers from the same
input and cache state. These CPU comparisons now also include deliberate
FP32-matrix and FP16-attention contract differences. These modes are
slow and change model/file-cache traffic. They never replace GPU results.

`DS4_ASAHI_PROFILE=1` reports forward wall time, dispatch counts, batch submit/
wait time, cache management, exposed read completion, cache allocation/reuse/
eviction counts and resident cache bytes. Benchmark log markers separate
warm-up from measurement. `moe_splits` counts layers that launch ready gate/up
slots before waiting, and `early_experts` counts those slots per forward.
These counters indicate scheduling opportunities, not measured overlap time.
The final runtime footer covers all passes. Cache timing excludes nested
GPU/read waits. `device_ms` uses firmware command start/end timestamps
when the kernel supports them; it overlaps host/I/O work and must not be added
to the host categories. Normal batching does not attribute that time to
individual operators. `DS4_ASAHI_PROFILE=ops` disables batching to collect
per-operator device timings; its throughput is not a normal-engine benchmark.
Sampling and diagnostic logging after the forward are outside the token
profile. Set the option to `0` or omit it to disable profiling.
See [RESULTS.md](RESULTS.md) for a measured decode breakdown.

## Provenance

The BSD-licensed offline assembler is the vendored
[dougallj/applegpu](https://github.com/dougallj/applegpu/tree/28dd80468d4a6c94fa4dac34ed488196f5fedc5f)
snapshot in `tools/asahi_smoke/vendor/`, with license and hashes retained.
Mesa compiler and packet definitions are pinned to
`ddaf85e353442d9d7f192fdcf1823e652e3f2ee3`; relevant packet definitions are
`src/asahi/genxml/cmdbuf.xml`, `src/asahi/libagx/libagx_dgc.h`,
`src/asahi/lib/agx_usc.h`, and `src/asahi/lib/agx_device.c`.
IQ2 tables come from `ds4_iq2_tables_cuda.inc`.
