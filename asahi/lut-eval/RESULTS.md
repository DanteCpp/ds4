# FP32 lookup tables for six-expert Asahi decode

Measured on an Apple M1 Max with 64 GiB running native Asahi on 2026-11-25. The IQ2 table reduced gate/up GPU time by 8.1%. The Q2 table increased down GPU time by 17.2%. The IQ2 implementation also changed two next-token choices in a 16-step replay. The standard decoder stays selected by default.

## Six-expert GPU time

| Complete operation | Current decoder, µs | Lookup, µs | Difference |
|---|---:|---:|---:|
| IQ2_XXS gate + up, 4096 inputs × 2048 outputs | 635.37 (634.34–636.81) | 583.79 (583.02–584.65) | 51.58 µs saved |
| Q2_K down + sum, 2048 inputs × 4096 outputs | 229.21 (229.13–229.48) | 268.68 (268.41–270.01) | 39.47 µs added |

Each entry is the median of four runs. Parentheses give the range of run medians. Each run used eight measured blocks of 64 calls after a warm-up block, with firmware timestamps and the resident synthetic weights from the existing hot-kernel benchmark. Runs used baseline, lookup, lookup, baseline order twice. Every lookup call built a fresh FP32 table on the GPU. Timings include the extra dispatch, its memory dependency, and the fused activation or six-expert sum. The 71 original compiled shader payloads match the saved baseline byte for byte.

The gate/up implementation builds 18 possible contributions per input pair. The lanes of a SIMD group share these values in registers to compute 32 output rows. The down implementation builds 16 subset sums per quartet, reads the original Q2_K codes, and applies each 16-weight group's own scale and minimum. At the measured shapes, gate/up alone saves an estimated 2.22 ms of GPU work across 43 layers. Enabling both saves an estimated 0.52 ms. These estimates exclude streaming and depend on how many split gate/up calls run.

## Q2 weight layout

A separate benchmark used the same nonzero synthetic weights and inputs for all three arms. In each of twelve measured rounds it rotated the order, reversing it every three rounds. Each block contained 64 calls. The packed layout stores the two four-bit plane indices in each byte, interleaves 16 output rows, and occupies exactly the original 84 bytes per 256 weights including metadata.

| Down implementation | Median µs | Measured range µs |
|---|---:|---:|
| Current Q2_K decoder | 229.12 | 228.02–229.75 |
| Register table, original Q2_K layout | 403.16 | 401.80–403.84 |
| Register table, prepacked plane indices | 332.88 | 332.16–333.39 |

Packing was done on the CPU ahead of timing to give the packed kernel the benefit of an offline conversion. Both table variants include input-table preparation. Their GPU output agreed bit for bit on all 4,096 rows and in a 67-row tail test. The relative L2 difference from the current decoder on the 4,096-row test was 1.95 × 10⁻⁷. The packed variant is available in the operator benchmark. Full-model measurements used the original GGUF.

## Model replay

DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf ran with a 16 GiB expert cache. The same 16 prompt tokens were processed together, followed by 16 fixed tokens from `asahi/streaming-workload.txt`, supplied one at a time. Each position yielded 129,280 FP32 output scores. The prompt scores matched across all modes. A second baseline run reproduced every score at all 17 positions.

| Decode mode | Matching next-token choices | Largest relative L2 difference across the 16 rows | Largest absolute score difference |
|---|---:|---:|---:|
| Q2 table only | 15/16 | 7.03% | 1.949 |
| IQ2 table only | 14/16 | 6.07% | 1.917 |
| Both tables | 14/16 | 5.51% | 1.917 |

Relative L2 divides the length of the score-difference vector by the length of the baseline score vector at that position. The combined mode changed the leading token at positions 22 and 25. The baseline margins between those competing tokens were 0.0924 and 0.0303. The weights and inputs retain their original precision. Table construction and accumulation regroup the FP32 arithmetic. This replay measures the resulting differences across the whole model. How much each later layer contributes remains unmeasured.

## SSD-streamed token generation

Each timing run started a fresh process, prefilled 16 tokens, and decoded the same 32 supplied tokens. Throughput covers the last 31 tokens and excludes startup and prefill. Each series interleaved four runs per mode. The OS file cache remained warm across processes. A local build overlapped part of the first series. The second series ran after all builds and tests finished.

| Mode | First series, median tokens/s (range) | Second series, median tokens/s (range) |
|---|---:|---:|
| Current decoder | 5.11 (4.01–5.82) | 4.36 (4.09–5.21) |
| IQ2 only | 5.22 (4.65–6.02) | 5.87 (4.50–6.46) |
| IQ2 and Q2 | 4.41 (4.16–5.97) | 5.14 (4.68–6.43) |

IQ2-only had the highest median in both series. The size of the lead varied substantially. The combined mode finished below baseline in the first series and above it in the second. In the second series even baseline processes accumulated 2.51–4.70 seconds in weight-read completion, and the different arithmetic modes requested slightly different weight ranges. These wall-clock runs establish the observed streaming rates. The 8.1% gate/up time reduction is the repeatable gain attributable to the IQ2 kernel.

## Reproduce

Run from the project root. The optional diagnostic switch `DS4_ASAHI_MOE_LUT` accepts `iq2`, `q2` or `both`. Leave it unset for the standard decoder. The benchmark commands set it per run. Checkpoints record the active arithmetic mode. Baseline and experimental session replay passed, including rejection of mismatched modes. All measurements and full-vocabulary dumps are written under `asahi/lut-eval/build/`.

```sh
make -j4 asahi asahi/test-metal-math
DS4_ASAHI_MOE_LUT=both ./asahi/test-metal-math
python3 asahi/lut-eval/measure.py kernels
python3 asahi/lut-eval/measure.py packed
python3 asahi/lut-eval/measure.py scores
python3 asahi/lut-eval/measure.py decode
```

The operator test covers an independent FP64 weight-and-dot reference, partial output tiles and all 64 ways to split gate/up into ready and missing experts. The streaming benchmark uses a single process at a time and supplies fixed tokens to every decoder.
