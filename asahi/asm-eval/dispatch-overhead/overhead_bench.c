/* asm-eval/dispatch-overhead: dispatch, barrier, submission and CPU-sync
 * overhead of the native Asahi runtime (ds4_asahi.c), using real graph
 * kernels at DS4 Flash decode shapes. Synthetic finite weights.
 *
 * E1 barrier cost: REPS dispatches of one op in ONE submission.
 *    dep   = every dispatch writes the same output (WAW) -> the runtime's
 *            hazard tracker emits a CDM barrier between every pair.
 *    indep = each dispatch writes a distinct output -> no barrier.
 *    (device_dep - device_indep)/(REPS-1) = cost of one barrier (drain+fill).
 * E2 sync round trip: {K dependent dispatches; ds4_asahi_flush} x ITERS.
 *    wall per iteration - device per iteration = GPU-idle gap per CPU sync.
 * E3 idle penalty: one fp-q8 4096x4096 dispatch after CPU idle of X us.
 *
 * Output lines "mark ..." are followed by the runtime's
 * "ds4: asahi profile pos=..." line, which carries wall_ms/device_ms. */
#define _GNU_SOURCE
#include "ds4_asahi.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { C = 4096, R = 4096, REPS = 64 };
#define MB (1ull << 20)
#define OFF_X    (0)
#define OFF_W    (1 * MB)      /* RMS weight 16 KiB */
#define OFF_OUT  (2 * MB)      /* 64 distinct 16 KiB outputs = 1 MiB */
#define OFF_Q8   (4 * MB)      /* 4096 x 4096 Q8 = 17 MiB */
#define OFF_F16  (22 * MB)     /* 1024 x 4096 F16 = 8 MiB */
#define BUF_BYTES (31 * MB)

static ds4_asahi *gpu; static ds4_asahi_buffer b;
static uint64_t now_ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1000000000ull+t.tv_nsec;}

/* one dispatch of op kind k writing output slot o */
static bool one(int k, unsigned o) {
    uint64_t out = b.va + OFF_OUT + (uint64_t)o * 16384;
    ds4_asahi_args a = {0};
    switch (k) {
    case 0: /* copy 32 floats: 1 workgroup */
        a = (ds4_asahi_args){.p = {out, b.va + OFF_X}, .n = {32}};
        return ds4_asahi_dispatch(gpu, AG_COPY, &a, 32);
    case 1: /* copy 4096 floats: 128 workgroups */
        a = (ds4_asahi_args){.p = {out, b.va + OFF_X}, .n = {4096}};
        return ds4_asahi_dispatch(gpu, AG_COPY, &a, 4096);
    case 2: /* RMS 4096, 1 row: one 256-lane group */
        a = (ds4_asahi_args){.p = {out, b.va + OFF_X, b.va + OFF_W}, .n = {4096, 1, 0}, .f = {1e-6f}};
        return ds4_asahi_dispatch(gpu, AG_RMS, &a, 1);
    case 3: /* F16 4096 -> 1024 */
        a = (ds4_asahi_args){.p = {out, b.va + OFF_F16, b.va + OFF_X}, .n = {C, 1024, 1}};
        return ds4_asahi_dispatch(gpu, AG_FP_SMALL, &a, 1024);
    case 4: /* Q8 4096 -> 1024 */
        a = (ds4_asahi_args){.p = {out, b.va + OFF_Q8, b.va + OFF_X}, .n = {C, 1024}};
        return ds4_asahi_dispatch(gpu, AG_FP_Q8, &a, 1024);
    case 5: /* Q8 4096 -> 4096 */
        a = (ds4_asahi_args){.p = {out, b.va + OFF_Q8, b.va + OFF_X}, .n = {C, R}};
        return ds4_asahi_dispatch(gpu, AG_FP_Q8, &a, R);
    case 6: /* Q8 4096 -> 512 (small projection, e.g. KV) */
        a = (ds4_asahi_args){.p = {out, b.va + OFF_Q8, b.va + OFF_X}, .n = {C, 512}};
        return ds4_asahi_dispatch(gpu, AG_FP_Q8, &a, 512);
    }
    return false;
}
static const char *kname[] = {"copy32", "copy4096", "rms4096", "f16_4096x1024", "q8_4096x1024", "q8_4096x4096", "q8_4096x512"};
enum { NK = 7 };

static void spin_us(unsigned us){uint64_t e=now_ns()+us*1000ull;while(now_ns()<e){}}

int main(int argc, char **argv) {
    unsigned blocks = argc > 1 ? (unsigned)atoi(argv[1]) : 7;
    setenv("DS4_ASAHI_PROFILE", "1", 1);
    setvbuf(stdout, NULL, _IOLBF, 0); setvbuf(stderr, NULL, _IOLBF, 0);
    char error[256] = {0};
    int fd = open("/dev/zero", O_RDONLY);
    gpu = ds4_asahi_open(fd, 32u << 20, 64u << 20, error, sizeof(error));
    if (!gpu) { fprintf(stderr, "%s\n", error); return 1; }
    if (!ds4_asahi_buffer_alloc(gpu, &b, BUF_BYTES)) { fprintf(stderr, "alloc\n"); return 1; }
    float *x = (float *)(b.cpu + OFF_X), *w = (float *)(b.cpu + OFF_W);
    for (unsigned i = 0; i < C; i++) { x[i] = ((int)(i % 17) - 8) * 0.03f; w[i] = 1.0f; }
    unsigned char *q = b.cpu + OFF_Q8; unsigned r = 1;
    for (size_t i = 0; i < (size_t)R * (C / 32) * 34; i++) { r = r * 1664525u + 1013904223u; q[i] = r >> 24; }
    for (size_t j = 0; j < (size_t)R * (C / 32) * 34; j += 34) { _Float16 d = .003f; memcpy(q + j, &d, 2); }
    _Float16 *f = (_Float16 *)(b.cpu + OFF_F16);
    for (unsigned i = 0; i < 1024u * C; i++) f[i] = ((int)(i % 31) - 15) * 0.01f;
    bool ok = true;

    /* E1: barrier cost. Block 0 warm-up. Alternate dep/indep order per block. */
    for (unsigned blk = 0; ok && blk < blocks; blk++)
        for (int k = 0; ok && k < NK; k++)
            for (int m2 = 0; ok && m2 < 2; m2++) {
                int dep = (m2 + blk + k) & 1;
                ds4_asahi_profile_begin(gpu);
                ok = ds4_asahi_batch_begin(gpu);
                for (unsigned i = 0; ok && i < REPS; i++) ok = one(k, dep ? 0 : i);
                if (!ds4_asahi_batch_end(gpu)) ok = false;
                fprintf(stderr, "mark E1 op=%s dep=%d block=%u reps=%u\n", kname[k], dep, blk, REPS);
                ds4_asahi_profile_end(gpu, blk);
            }

    /* E2: CPU sync round trip. K dependent dispatches then flush, 100 iters,
     * and a control with the same work in one batch per 100 iterations. */
    const unsigned Ks[] = {1, 10, 25, 50};
    for (unsigned blk = 0; ok && blk < 3; blk++)
        for (unsigned ki = 0; ok && ki < 4; ki++)
            for (int kind = 0; ok && kind < 2; kind++) {
                int k = kind ? 4 : 0; unsigned K = Ks[ki];
                /* sync-per-iteration */
                ds4_asahi_profile_begin(gpu);
                ok = ds4_asahi_batch_begin(gpu);
                for (unsigned it = 0; ok && it < 100; it++) {
                    for (unsigned i = 0; ok && i < K; i++) ok = one(k, 0);
                    if (ok) ok = ds4_asahi_flush(gpu);
                }
                if (!ds4_asahi_batch_end(gpu)) ok = false;
                fprintf(stderr, "mark E2 op=%s K=%u sync=1 iters=100 block=%u\n", kname[k], K, blk);
                ds4_asahi_profile_end(gpu, blk);
                /* control: no intermediate syncs (batched, may roll over arenas) */
                ds4_asahi_profile_begin(gpu);
                ok = ds4_asahi_batch_begin(gpu);
                for (unsigned it = 0; ok && it < 100; it++)
                    for (unsigned i = 0; ok && i < K; i++) ok = one(k, 0);
                if (!ds4_asahi_batch_end(gpu)) ok = false;
                fprintf(stderr, "mark E2 op=%s K=%u sync=0 iters=100 block=%u\n", kname[k], K, blk);
                ds4_asahi_profile_end(gpu, blk);
            }

    /* E3: idle penalty (DVFS). Single 17 MiB Q8 matvec after CPU idle. */
    const unsigned idles[] = {0, 100, 500, 2000, 5000, 20000};
    for (unsigned blk = 0; ok && blk < 3; blk++)
        for (unsigned ii = 0; ok && ii < 6; ii++)
            for (unsigned rep = 0; ok && rep < 8; rep++) {
                /* keep GPU busy first so every sample starts from the same state */
                ok = ds4_asahi_batch_begin(gpu);
                for (unsigned i = 0; ok && i < 16; i++) ok = one(5, 0);
                if (!ds4_asahi_batch_end(gpu)) ok = false;
                if (idles[ii] >= 1000) usleep(idles[ii]); else spin_us(idles[ii]);
                ds4_asahi_profile_begin(gpu);
                ok = ok && ds4_asahi_batch_begin(gpu);
                if (ok) ok = one(5, 0);
                if (!ds4_asahi_batch_end(gpu)) ok = false;
                fprintf(stderr, "mark E3 idle_us=%u rep=%u block=%u\n", idles[ii], rep, blk);
                ds4_asahi_profile_end(gpu, blk);
            }
    if (!ok) fprintf(stderr, "error: %s\n", ds4_asahi_error(gpu));
    ds4_asahi_buffer_free(gpu, &b);
    ds4_asahi_close(gpu);
    close(fd);
    return ok ? 0 : 1;
}
