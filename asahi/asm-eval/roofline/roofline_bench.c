/* asm-eval/roofline: warm (SLC-resident) vs cold (rotating > SLC) firmware
 * timing of the decode matvec kernels at DS4 Flash shapes, plus a copy-bandwidth
 * and an empty-dispatch control. Uses the unmodified ds4_asahi runtime.
 * Each block = one submission of `reps` dispatches; block 0 is warm-up.
 * Output: "rl op=<name> mode=<hot|cold|coldnb> block=<b> reps=<n> bytes=<B>"
 * followed by the runtime's "op=batch ... device_ms=" line.
 *   hot    : same weight set each dispatch, same output (barrier between)
 *   cold   : weight set rotates over a pool >> 48 MB SLC, same output (barrier)
 *   coldnb : rotating weights, distinct outputs (no hazard => no barrier)   */
#include "ds4_asahi.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#define __device__ static
#define __constant__ const
#include "ds4_iq2_tables_cuda.inc"

#define MB (1ull << 20)
#define POOL_OFF (16 * MB)
#define POOL_BYTES (640 * MB)
#define BUF_BYTES (POOL_OFF + POOL_BYTES)
/* small-buffer layout */
#define OFF_TABLES 0
#define OFF_X (1 * MB)          /* 32768 floats */
#define OFF_ROUTE (2 * MB)
#define OFF_MID (3 * MB)        /* 6*2048 floats */
#define OFF_OUT (4 * MB)        /* 64 distinct output slots of 128 KiB */

static unsigned rng = 12345;
static unsigned rnd(void) { rng = rng * 1664525u + 1013904223u; return rng; }

enum { OP_Q8_4096, OP_Q8_QB, OP_Q8_OB, OP_PAIR_Q8, OP_MOE_GATE, OP_MOE_DOWN, OP_SMALL, OP_IQ2, OP_COPY, OP_FILL, NOPS };
static const char *names[NOPS] = {"fp-q8-4096x3840", "fp-q8-1024x15392", "fp-q8-8192x1920", "fp-pair-q8-4096x2048",
    "fp-moe-gate-6x", "fp-moe-down-6x", "fp-small-f16-4096x1024", "fp-iq2-4096x2048", "copy-64MiB", "fill-32"};

int main(int argc, char **argv) {
    unsigned blocks = argc > 1 ? (unsigned)atoi(argv[1]) : 5;
    setenv("DS4_ASAHI_PROFILE", "1", 1);
    char error[256] = {0};
    int fd = open("/dev/zero", O_RDONLY);
    if (fd < 0) { perror("/dev/zero"); return 1; }
    ds4_asahi *gpu = ds4_asahi_open(fd, 32u << 20, 64u << 20, error, sizeof(error));
    if (!gpu) { fprintf(stderr, "%s\n", error); return 1; }
    ds4_asahi_buffer b = {0};
    if (!ds4_asahi_buffer_alloc(gpu, &b, BUF_BYTES)) { fprintf(stderr, "alloc: %s\n", ds4_asahi_error(gpu)); return 1; }
    memcpy(b.cpu + OFF_TABLES, cuda_iq2xxs_grid, 2048);
    memcpy(b.cpu + OFF_TABLES + 2048, cuda_ksigns_iq2xs, 128);
    float *x = (float *)(b.cpu + OFF_X), *route = (float *)(b.cpu + OFF_ROUTE), *mid = (float *)(b.cpu + OFF_MID);
    for (unsigned i = 0; i < 32768; i++) x[i] = ((int)(i % 17) - 8) * 0.03f;
    for (unsigned e = 0; e < 6; e++) route[e] = .07f * (e + 1);
    for (unsigned i = 0; i < 6 * 2048; i++) mid[i] = ((int)(i % 13) - 6) * 0.01f;
    /* Pool: random bytes; every 2-byte aligned half that would be a block
     * scale is overwritten per-op below only where it matters for finiteness.
     * Random halves can be inf/nan; keep high byte small so all halves are finite. */
    uint8_t *pool = b.cpu + POOL_OFF;
    for (size_t i = 0; i < POOL_BYTES; i += 4) { unsigned r = rnd(); memcpy(pool + i, &r, 4); }
    for (size_t i = 1; i < POOL_BYTES; i += 2) pool[i] &= 0x1f; /* |half| < 2^-8 region, finite */

    const uint64_t pool_va = b.va + POOL_OFF;
    bool ok = true;
    for (unsigned op = 0; ok && op < NOPS; op++) {
        uint64_t set_bytes;
        unsigned reps = 64;
        switch (op) {
        case OP_Q8_4096: set_bytes = 3840ull * 4096 / 32 * 34; break;
        case OP_Q8_QB: set_bytes = 15392ull * 1024 / 32 * 34; break;
        case OP_Q8_OB: set_bytes = 1920ull * 8192 / 32 * 34; break;
        case OP_PAIR_Q8: set_bytes = 2ull * 2048 * 4096 / 32 * 34; break;
        case OP_MOE_GATE: set_bytes = 12ull * 2048 * 16 * 66; break;
        case OP_MOE_DOWN: set_bytes = 6ull * 4096 * 8 * 84; break;
        case OP_SMALL: set_bytes = 1024ull * 4096 * 2; break;
        case OP_IQ2: set_bytes = 2048ull * 16 * 66; break;
        case OP_COPY: set_bytes = 64 * MB; reps = 8; break;
        default: set_bytes = 128; break;
        }
        set_bytes = (set_bytes + 65535) & ~65535ull;
        unsigned nsets = (unsigned)(POOL_BYTES / set_bytes);
        if (nsets > 64) nsets = 64;
        if (op == OP_COPY) nsets = 4; /* src slots 0..3 of 64 MiB, dst at +320 MiB */
        for (unsigned mode = 0; ok && mode < 3; mode++) {
            if (op == OP_COPY && mode == 2) continue;
            unsigned rot = 0;
            for (unsigned block = 0; ok && block < blocks; block++) {
                ds4_asahi_profile_begin(gpu);
                ok = ds4_asahi_batch_begin(gpu);
                for (unsigned i = 0; ok && i < reps; i++) {
                    unsigned set = mode == 0 ? 0 : (rot++ % nsets);
                    uint64_t w = pool_va + set * set_bytes;
                    uint64_t out = b.va + OFF_OUT + (mode == 2 ? (i % 64) * 131072ull : 0);
                    ds4_asahi_args a = {0};
                    enum ds4_asahi_op id; unsigned threads;
                    switch (op) {
                    case OP_Q8_4096: a = (ds4_asahi_args){.p = {out, w, b.va + OFF_X}, .n = {4096, 3840}}; id = AG_FP_Q8; threads = 3840; break;
                    case OP_Q8_QB: a = (ds4_asahi_args){.p = {out, w, b.va + OFF_X}, .n = {1024, 15392}}; id = AG_FP_Q8; threads = 15392; break;
                    case OP_Q8_OB: a = (ds4_asahi_args){.p = {out, w, b.va + OFF_X}, .n = {8192, 1920}}; id = AG_FP_Q8; threads = 1920; break;
                    case OP_PAIR_Q8:
                        a = (ds4_asahi_args){.p = {out, w, b.va + OFF_X}, .n = {4096, 2048}, .f = {10}};
                        a.p[6] = w + 2048ull * 4096 / 32 * 34; id = AG_FP_PAIR_Q8; threads = 2048; break;
                    case OP_MOE_GATE:
                        a = (ds4_asahi_args){.p = {out, 0, b.va + OFF_X, b.va + OFF_ROUTE}, .n = {4096, 2048, 63}, .f = {10}};
                        a.p[16] = b.va + OFF_TABLES;
                        for (unsigned k = 0; k < 12; k++) a.p[4 + k] = w + k * (2048ull * 16 * 66);
                        id = AG_FP_MOE_GATE; threads = 6 * 2048; break;
                    case OP_MOE_DOWN:
                        a = (ds4_asahi_args){.p = {out, 0, b.va + OFF_MID}, .n = {2048, 4096}};
                        for (unsigned k = 0; k < 6; k++) a.p[4 + k] = w + k * (4096ull * 8 * 84);
                        id = AG_FP_MOE_DOWN; threads = 4096; break;
                    case OP_SMALL: a = (ds4_asahi_args){.p = {out, w, b.va + OFF_X}, .n = {4096, 1024, 1}}; id = AG_FP_SMALL; threads = 1024; break;
                    case OP_IQ2: a = (ds4_asahi_args){.p = {out, w, b.va + OFF_X, 0, b.va + OFF_TABLES}, .n = {4096, 2048}}; id = AG_FP_IQ2; threads = 2048; break;
                    case OP_COPY:
                        a = (ds4_asahi_args){.p = {pool_va + 320 * MB, mode == 0 ? pool_va : w}, .n = {(unsigned)(64 * MB / 4)}};
                        id = AG_COPY; threads = (unsigned)(64 * MB / 4); break;
                    default: a = (ds4_asahi_args){.p = {out}, .n = {32}, .f = {1}}; id = AG_FILL; threads = 32; break;
                    }
                    ok = ds4_asahi_dispatch(gpu, id, &a, threads);
                }
                if (!ds4_asahi_batch_end(gpu)) ok = false;
                fprintf(stderr, "rl op=%s mode=%s block=%u reps=%u bytes=%llu sets=%u\n", names[op],
                        mode == 0 ? "hot" : mode == 1 ? "cold" : "coldnb", block, reps,
                        (unsigned long long)set_bytes, nsets);
                ds4_asahi_profile_end(gpu, block);
            }
        }
    }
    if (!ok) fprintf(stderr, "error: %s\n", ds4_asahi_error(gpu));
    ds4_asahi_buffer_free(gpu, &b);
    ds4_asahi_close(gpu);
    close(fd);
    return ok ? 0 : 1;
}
