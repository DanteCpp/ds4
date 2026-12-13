# Qwen3.5 on Vulkan

This experimental DwarfStar target runs single-turn text prompts on the dense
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

Generation is greedy. The default prompt batch is 32 tokens, the context is
1,024 and the generation limit is 32. Use `--batch` up to 64 and `--ctx` up
to 8,192. The FP32 attention cache consumes 64 KiB per context token across
the eight attention layers. The runner rejects requests exceeding the budget.
`--check` validates the layout and prints the prompt token IDs without GPU
inference. `--logits FILE` creates a new file of 248,320 native FP32 values per prediction,
including a stop prediction if one is reached.

## Execution

The runner uses DwarfStar's mmap GGUF parser, Qwen BPE and ChatML, sampler,
Vulkan command ring, allocator and convolution and recurrent preparation shader.
The new graph runs three Gated DeltaNet layers followed by one gated attention
layer eight times. The packed matrix kernels specialize for wave width and
weight type. A wave computes one output row, reusing dequantized vectors
across up to eight prompt tokens. Recurrent state stays in registers across
each prompt batch. Attention uses an online softmax and partial rotary
embeddings. The 4B model shares the output projection with the embeddings.

Resident mode keeps layer weights and the output matrix in GPU buffers.
`--stream-weights` alternates two buffers and overlaps host copies with GPU
execution. It also tiles the vocabulary projection. This reduces GPU memory
usage at a bandwidth cost. The memory-mapped model still uses the OS page
cache. If it cannot stay in RAM, each generated token may require a full
model read from storage.

## Container

```sh
docker build --platform linux/amd64 -t ds4-qwen35:vega-opt -f qwen35/Dockerfile .
docker run --rm --network none --device "$RENDER" --group-add "$(stat -c %g "$RENDER")" \
    -v "$MODEL:/model.gguf:ro" ds4-qwen35:vega-opt \
    -m /model.gguf -p 'What is the capital of France?' --stream-weights
```

Use absolute paths for `MODEL` and the selected DRM render node in `RENDER`.
The runtime contains Mesa Vulkan drivers. No model weights are embedded.

## Checks

```sh
make VULKAN=1 test-qwen35
./qwen35/check.sh "$MODEL"
```

The first command compares the three packed matrix types to independent CPU
dot products for single-token and batched prompts and checks embedding reads.
The second requires enough memory for resident mode. It compares all logits
across resident, single-token prefill and streamed runs on the same GPU, checks
the context guard and asks a factual question. GPU and driver combinations
can round differently. These are smoke and consistency checks, not a quality
benchmark. Reported prompt throughput includes first-use shader compilation.
