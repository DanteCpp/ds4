# Qwen3.5 on Vulkan

This experimental DwarfStar target runs independent text prompts on the dense
Qwen3.5 4B and 9B models. It builds a separate `ds4-qwen35` executable. The
existing `ds4`, `ds4-server` and agent targets retain their model selection.
There is no HTTP listener, image encoder, tool parser or persistent chat cache
in this target.

## Run

Use a C compiler, GNU make, Vulkan 1.3 headers and loader, glslc and a physical
GPU with 32- or 64-lane arithmetic subgroups. Run from the repository root.

```sh
make -j4 VULKAN=1 ds4-qwen35
./ds4-qwen35 -m "$MODEL" -p 'Explain the water cycle.' -n 128
printf '%s\n' 'What is 4+5?' 'What is the capital of Italy?' | ./ds4-qwen35 -m "$MODEL" --stdin
./ds4-qwen35 -m "$MODEL" -p 'What is 12 times 13?' --stream-weights --think -n 256
```

Set `MODEL` to a trusted local GGUF. The target checks the dense layout,
tokenizer, dimensions and tensor encodings. It expects packed Q4_K, Q5_K and
Q6_K matrices with F32 normalization and convolution parameters. Known files
from the [4B](https://huggingface.co/mradermacher/Huihui-Qwen3.5-4B-abliterated-i1-GGUF)
and [9B](https://huggingface.co/mradermacher/Huihui-Qwen3.5-9B-abliterated-i1-GGUF)
repositories are listed below with SHA-256 digests.

```text
7271e08993f5dbaf9c8fcdaf727c0fb2e42c21beea0d1f27e2a943bed4e81b64  Huihui-Qwen3.5-4B-abliterated.i1-Q4_K_M.gguf
1b251677521c3452c4e2eb8cdb1504d40d0c2e64f77cd4222cfd17cbe2d195fc  Huihui-Qwen3.5-9B-abliterated.i1-Q4_K_M.gguf
```

Use `--stdin` to keep the model loaded for multiple requests. It reads one
prompt per line and loads weights on the first request. The runner clears
convolution history and recurrent state before each prompt. It resets the
attention position and overwrites KV rows before use. It
keeps compiled pipelines until EOF. Responses may contain line breaks.

Generation is greedy. The default prompt batch is 256 tokens on AMD wave64 GPUs
with sufficient shared memory and 32 elsewhere. The default context is
1,024 and the generation limit is 32. Use `--batch` up to 256 and `--ctx` up
to 8,192. The FP16 attention cache consumes 32 KiB per context token across
the eight attention layers. The runner rejects requests exceeding the budget.
`--check` validates the layout and prints the prompt token IDs without GPU
inference. `--logits FILE` creates a new file of 248,320 native FP32 values per prediction,
including a stop prediction if one is reached. It also checks the GPU's greedy
selection against DwarfStar's CPU sampler. With `--stdin`, all predictions
are written consecutively.

## Execution

The runner uses DwarfStar's mmap GGUF parser, Qwen BPE and ChatML, sampler,
Vulkan command ring, allocator and convolution and recurrent preparation shader.
The new graph runs three Gated DeltaNet layers followed by one gated attention
layer eight times. The packed matrix kernels specialize for wave width and
weight type. The 4B model shares the output projection with the embeddings.

For AMD wave64, single-token decode and 1–4 token verification use a multi-row
factored GEMV (`qwen35_mm4`, 4 rows/wave with split low/high activation passes
to keep high wave occupancy, plus fused `gate + up + SwiGLU` in one dispatch).
On resident upload, Q6_K blocks (210 bytes) are zero-padded to 224 bytes for
16-byte aligned 64-bit loads. From 24 prompt tokens the kernel shares FP32
weight and activation tiles across 64 rows and 64 tokens. From 96 tokens the
128 × 128 kernel pairs token columns with 64-bit aligned LDS reads and
accumulates 32 products in FP16 before adding each partial sum to FP32
registers. This can change logits and occasionally change a greedy choice. For
diagnostics, set `DS4_Q35_GEMM=1` for FP32 tiles or `DS4_Q35_GEMM=0` for the
one-wave projection. Keep the same batch size when comparing target-only and
speculative runs.

A 64-lane wave keeps eight recurrent rows in registers using 16-lane sub-groups
(four rows in parallel with 4-step DPP reductions and 128-bit state loads).
Grouped attention stores K and V in FP16 and shares them across query heads.
Long prompts use a single-pass fused FlashAttention kernel (16 tokens per
workgroup, 16 KiB LDS, exact FP32 QK/PV math, zero intermediate score buffer).
Decode and multi-token verification use shared-KV splitKV over 64-token FP16 KV
blocks (~9 MiB scratch at 8,192 context). Short contexts use online attention
directly. `DS4_Q35_ONLINE=1` disables the splitKV/FlashAttention paths and
their scratch allocation for comparison.

By default, the runner uploads all weights once, including the 9B model's
separate embedding matrix. Vulkan buffers hold the weights, activations,
KV cache, recurrent state, logits and greedy selection. The GPU gathers prompt
embeddings by token ID. Each subsequent step reads the previous winning ID
directly from the GPU result buffer. Only that ID is read back for decoding
and stop checks during normal generation. The CPU handles tokenization, command
submission and text output. On an integrated GPU, Vulkan allocations use
shared system memory.

The tested 4B and 9B files use about 2,625 and 5,452 MiB of resident weight
buffers (including 224-byte aligned Q6_K padding). Allow an additional 72 MiB
plus 32 KiB per context token for state and scratch (plus ~9 MiB splitKV
scratch on wave64), and leave room for the driver and allocator. The runner
fails if it cannot allocate the buffers. To opt into the smaller memory
footprint, use `--stream-weights`.

`--stream-weights` alternates two buffers and overlaps host copies with GPU
execution. It also tiles the vocabulary projection. This reduces GPU memory
usage at a bandwidth cost. The memory-mapped model still uses the OS page
cache. If it cannot stay in RAM, each generated token may require a full
model read from storage.

## Optional adaptive multi-step MTP

The two Huihui files above have 32 trunk blocks and no NextN predictor. The
optional predictor comes from Unsloth's Qwen3.5 [4B](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)
or [9B](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF) Q4_K_M release.
The helper uses Python 3 and curl to read just the 15 predictor tensors from
pinned revisions. It checks SHA-256 before creating the output. Use the same
size as the target model and a new path for the file.

```sh
python3 qwen35/fetch_mtp.py 4 mtp4.gguf
./ds4-qwen35 -m "$MODEL" --mtp mtp4.gguf -p 'Write an insertion sort in Python.' -n 128
./qwen35/check.sh "$MODEL" mtp4.gguf
```

This is an experimental combination of different checkpoints. The predictor
uses the resident target embedding and output matrices. It pairs each target
hidden state with the following token and maintains a separate FP16 attention
cache from prefill onward. A single GPU submission drafts 1 to 3 speculative
tokens adaptively (growing on full acceptance, shrinking on any rejection) and
verifies them along with the known token in one multi-token trunk pass. All
verified tokens share one read of the packed weights and FP16 KV cache. The
target evaluates the full vocabulary. Only a prefix matching its greedy choices
advances the state; on any rejection the runner swaps in the corresponding GPU
snapshot of the convolution and Gated DeltaNet state and rewinds the KV
position.

The draft initially scores 32,768 vocabulary rows (~1.9 ms/draft on Vega 8). If
at least 12 of the last 32 emitted token IDs fall outside that range (e.g.
non-Latin scripts), it expands to the full vocabulary until the condition
clears. To fix the draft size, set `--mtp-rows` between 1 and 248,320. This
option only affects guesses. The counters report accepted guesses over
attempted guesses. Unpredictable output can make MTP slower. MTP requires
resident weights. Budget about 78.8 MiB (4B) or 162.9 MiB (9B) for the
predictor and another 168 MiB plus 4 KiB per context token for 3-step
snapshots, scratch and predictor KV.

On the Vega 8 test machine the default RADV device-local heap was 5.34 GiB.
For 9B with MTP, set `radv_enable_unified_heap_on_apu=true` in the process
environment before creating the Vulkan device. This [Mesa RADV option](https://docs.mesa3d.org/drivers/radv.html)
allows the integrated GPU to use a unified heap. Check available system
memory before starting a large model.

## Container

```sh
docker build --platform linux/amd64 -t ds4-qwen35:vega-tiled -f qwen35/Dockerfile .
docker run --rm --network none --device "$RENDER" --group-add "$(stat -c %g "$RENDER")" \
    -v "$MODEL:/model.gguf:ro" ds4-qwen35:vega-tiled \
    -m /model.gguf -p 'What is the capital of France?'
```

Use absolute paths for `MODEL` and the selected DRM render node in `RENDER`.
The runtime contains Mesa Vulkan drivers. No model weights are embedded.

## Checks

```sh
make VULKAN=1 test-qwen35
./qwen35/check.sh "$MODEL"
```

The first command compares Q4_K, Q5_K, Q6_K and Q8_0 with independent CPU
dot products for single-token and batched prompts. It tests indexed embedding
reads, residual addition, greedy selection, ties and invalid logits. On wave64 it
also compares tiled and split KV attention against online attention.
The second requires enough memory for resident mode. It compares all logits
across resident, repeated, single-token prefill and streamed runs on the same GPU, checks
the context guard and asks a factual question. Passing a second predictor file
also checks speculative decoding, wide prefill and forced rejections. GPU and driver combinations
can round differently. These are smoke and consistency checks, not a quality
benchmark. The first prompt timing includes first-use shader compilation. Timings exclude
model loading and state reset.

## Vega benchmarks

Run `qwen35/bench.sh "$MODEL" "$MTP"` to alternate two independent requests
twice. Omit the predictor argument to measure ordinary greedy decoding.
Use `qwen35/bench.sh --prompts` to pipe the same inputs into a container.
With the current root README the prompts have 500 and 2,537 tokens on 4B.
Check the runner's counts if that document changes. The longer request asks
for a counting sequence with high draft acceptance. Report other kinds of
completion separately.

The container ships with the packaged Mesa driver. For a driver experiment,
apply [radv-vega.patch](radv-vega.patch) to a clean Mesa 25.0.7 checkout
with `git apply`. Build a headless RADV driver with ACO and use a private ICD
manifest pointing to the resulting library. Set `VK_DRIVER_FILES` to that
manifest for the benchmark process only. Compare the same driver with and
without `RADV_PERFTEST=vega_compute`. This experimental option enables a
unified APU heap and permits FP32 FMA contraction in compute shaders on
GFX9 APUs. It did not consistently improve whole-model throughput on Vega 8.
