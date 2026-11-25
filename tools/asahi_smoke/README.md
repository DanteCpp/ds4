# Native Asahi / DeepSeek V4 Flash smoke tests

This is a small diagnostic program, **not a ds4 inference backend**. It submits
hand-assembled G13 kernels through the Asahi DRM UAPI. It links only libdrm,
liburing, libm and libc; Vulkan, OpenCL and Metal are not used.

Run from the project root:

```sh
make -C tools/asahi_smoke smoke
```

Requirements: M1 Pro/Max/Ultra-class G13X hardware with the compatible Asahi
UAPI, C compiler, Python 3, libdrm and liburing development files. The test
checks the driver and GPU generation before dispatching. It uses one 16 MiB
GEM allocation and a 4 MiB host reference buffer; it does not load the model
into RAM. GPU waits are bounded to two seconds and asynchronous reads to five.

The default model is the DeepSeek V4 Flash Q2 GGUF in `gguf/`. Its `.part` file
is accepted **only for complete tensor ranges already present**. This does not
validate the download's authenticity or completeness. The default suite uses
layers 0, 7 and 14, with expert IDs 0, 7, 31, 63, 127 and 255 in each layer:

```sh
python3 tools/asahi_smoke/run.py --model /path/to/model.gguf \
  --layers 0,7,14 --experts 0,7,31,63,127,255
```

## Checks

- CPU/GPU shared buffer allocation and GPU virtual-address binding.
- Exact GPU copy of 4 MiB read from a real expert tensor's file range.
- Buffered pread, ordinary asynchronous io_uring reads, GEM buffer
  registration, and O_DIRECT reads into both GEM and ordinary host memory.
  GEM registration failure is recorded as an unsupported capability, not
  treated as failure of the working buffered streaming path.
- Before the asynchronous read, the tested file range is evicted using
  `POSIX_FADV_DONTNEED`. `/proc/self/io` records storage read bytes. No global
  cache flushing is performed.
- IQ2_XXS gate/up and Q2_K down matrix-vector products using actual expert
  weights. A GPU kernel computes 32-element partial dot products; a second
  GPU kernel reduces them. All output rows are compared with an independent
  scalar CPU reference using `abs_error <= 1e-4 + 1e-4 * abs(reference)`.
- Dependent chains of 1, 100 and 1,000 dispatches, nine repetitions each.
  Each dispatch increments the same 32 values; every result is checked.
  Barriers follow Mesa's conservative G13X policy.

Outputs are in `results/summary.json` and individual text logs. GPU timings
include submission and host waiting, exclude disk I/O, and are affected by
clock changes and other desktop GPU use. The dot-product kernels are designed
for correctness testing, not performance. They do not exercise routing,
activation functions, attention, KV state, an expert cache, or a whole token.
Inputs are deterministic synthetic activation vectors, not traced activations.

## Initial results on 2026-11-16

Machine: M1 Max (G13C), 64 GB, kernel `7.2.11-14-1-ARCH`.
The local file contains 27.60 GiB of an expected 80.76 GiB model.
All **55 tests passed**: 54 complete expert projection checks and one
copy/dependent-dispatch test. Maximum relative L2 error was `2.32e-7`.

| Observation | Result |
| --- | --- |
| IQ2_XXS projection, median submit + wait | 1.289 ms |
| Q2_K projection, median submit + wait | 0.957 ms |
| 1,000 dependent dispatches, median total | 2.576 ms |
| Evicted-range asynchronous 4 MiB read, median | 3.451 ms |
| Fixed-buffer registration of GEM mapping | EFAULT |
| Fixed-buffer registration of ordinary host memory | Passed |
| Buffered asynchronous read into GEM, followed by native GPU use | Passed |

O_DIRECT reads returned successfully, but warm reads reported **zero storage
read bytes**, including into ordinary host buffers. FIEMAP reported an encoded
extent in the sampled Btrfs range. These results do **not** establish direct
NVMe DMA into GPU buffers or a zero-copy path; buffered fallback is consistent
with the observations. Ordinary buffered io_uring streaming works.

No full-model generation was run. These numbers cannot establish tokens/s or
Metal parity. A production implementation needs the remaining model data,
the rest of the model's GPU operators, memory/cache management and integration
with ds4's execution graph.

## Source provenance

`vendor/` contains the BSD-licensed assembler and its dependencies from
[dougallj/applegpu](https://github.com/dougallj/applegpu/tree/28dd80468d4a6c94fa4dac34ed488196f5fedc5f),
commit `28dd80468d4a6c94fa4dac34ed488196f5fedc5f`. Its license is retained as
`vendor/LICENSE`; exact downloaded files and hashes are in `vendor/sources.json`.

The C packet encoder follows the MIT-licensed Mesa 26.2.5 sources, commit
`ddaf85e353442d9d7f192fdcf1823e652e3f2ee3`:

- `src/asahi/genxml/cmdbuf.xml`: packet fields.
- `src/asahi/libagx/libagx_dgc.h`: dispatch/barrier construction.
- `src/asahi/lib/agx_usc.h`: shader resource configuration.
- `src/asahi/lib/agx_device.c`: VM and queue initialization.

The quantization tables are included from ds4's existing
`ds4_iq2_tables_cuda.inc`; layout/reference formulas follow `ds4.c`.
The installed `/usr/include/drm/asahi_drm.h` supplies the kernel UAPI.
