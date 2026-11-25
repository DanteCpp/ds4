/* hand-asm-history lens: firmware-timed microbench.
 * Part 1: the shipped hand-assembled MMA prefill tiles (mma_f16, mma_q8) at
 *         K=4096, 4096 rows, 32..512 tokens -> TFLOP/s.
 * Part 2: hand-assembled streaming kernels placed in the mma_f32/iq2/q2/
 *         f16_scaled slots by gen_kernels.py -> GB/s for serial vs batched
 *         vs ping-pong scoreboard use, and low occupancy.
 * Each measurement: one submission of REPS dispatches, device_ms from the
 * firmware timestamps printed by ds4_asahi_profile_end; block 0 = warm-up. */
#include "ds4_asahi.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define MB (1ull << 20)
enum { K = 4096, ROWS = 4096, REPS = 16, BLOCKS = 4 };

static void run(ds4_asahi *g, const char *name, enum ds4_asahi_op op, ds4_asahi_args *a, unsigned threads, unsigned block, double work, const char *unit) {
    ds4_asahi_profile_begin(g);
    bool ok = ds4_asahi_batch_begin(g);
    for (unsigned i = 0; ok && i < REPS; i++) ok = ds4_asahi_dispatch(g, op, a, threads);
    if (!ds4_asahi_batch_end(g)) ok = false;
    fprintf(stderr, "bench name=%s block=%u reps=%u work=%.6g unit=%s\n", name, block, REPS, work, unit);
    ds4_asahi_profile_end(g, block);
    if (!ok) { fprintf(stderr, "%s\n", ds4_asahi_error(g)); exit(1); }
}

int main(void) {
    setenv("DS4_ASAHI_PROFILE", "1", 1);
    char err[256] = {0};
    int fd = open("/dev/zero", O_RDONLY);
    ds4_asahi *g = ds4_asahi_open(fd, 32u << 20, 64u << 20, err, sizeof err);
    if (!g) { fprintf(stderr, "%s\n", err); return 1; }
    ds4_asahi_buffer b = {0};
    const uint64_t OFF_W = 0, OFF_X = 40 * MB, OFF_O = 50 * MB, OFF_S = 64 * MB, BYTES = 200 * MB;
    if (!ds4_asahi_buffer_alloc(g, &b, BYTES)) { fprintf(stderr, "alloc %s\n", ds4_asahi_error(g)); return 1; }
    _Float16 *w = (_Float16 *)(b.cpu + OFF_W);
    for (size_t i = 0; i < (size_t)ROWS * K; i++) w[i] = (float)((int)(i % 31) - 15) * 0.001f;
    float *x = (float *)(b.cpu + OFF_X);
    for (size_t i = 0; i < 512ull * K; i++) x[i] = (float)((int)(i % 17) - 8) * 0.01f;
    float *s = (float *)(b.cpu + OFF_S);
    for (size_t i = 0; i < 128 * MB / 4; i++) s[i] = 1.0f;
    const unsigned toks[] = {32, 128, 512};
    for (unsigned blk = 0; blk < BLOCKS; blk++) {
        for (unsigned ti = 0; ti < 3; ti++) {
            unsigned t = toks[ti];
            ds4_asahi_args a = {.p = {b.va + OFF_O, b.va + OFF_W, b.va + OFF_X, 0}, .n = {K, ROWS, t, K, ROWS}};
            char nm[64];
            snprintf(nm, sizeof nm, "mma_f16_t%u", t);
            run(g, nm, AG_MMA_F16, &a, ROWS, blk, 2.0 * K * ROWS * t, "flop");
            /* Q8 weights: reuse the F16 bytes reinterpreted (finite halves at 34-byte strides are fine for timing) */
            snprintf(nm, sizeof nm, "mma_q8_t%u", t);
            run(g, nm, AG_MMA_Q8, &a, ROWS, blk, 2.0 * K * ROWS * t, "flop");
        }
        /* vector multi-token path for comparison (tokens <= 8) */
        {
            ds4_asahi_args a = {.p = {b.va + OFF_O, b.va + OFF_W, b.va + OFF_X, 0}, .n = {K, ROWS, 8, K, ROWS, 1}};
            run(g, "mm_small_f16_t8", AG_MM_SMALL, &a, ROWS, blk, 2.0 * K * ROWS * 8, "flop");
            ds4_asahi_args a1 = {.p = {b.va + OFF_O, b.va + OFF_W, b.va + OFF_X}, .n = {K, ROWS, 1}};
            run(g, "fp_small_f16_t1", AG_FP_SMALL, &a1, ROWS, blk, (double)K * ROWS * 2, "byte");
        }
        /* streaming kernels: groups = ROWSn/64 workgroups of 128 threads */
        {
            const unsigned groups = 512, T = groups * 128;  /* 65536 threads x 128 x 16 B = 128 MiB */
            ds4_asahi_args a = {.p = {b.va + OFF_O, b.va + OFF_S}, .n = {T, groups * 64, 1}};
            double bytes = (double)T * 128 * 16;
            run(g, "stream_serial_occ1024", AG_MMA_F32, &a, groups * 64, blk, bytes, "byte");
            run(g, "stream_batch8_occ1024", AG_MMA_IQ2, &a, groups * 64, blk, bytes, "byte");
            run(g, "stream_pingpong8x2_occ640", AG_MMA_Q2, &a, groups * 64, blk, bytes, "byte");
            run(g, "stream_serial_occ384", AG_MMA_F16_SCALED, &a, groups * 64, blk, bytes, "byte");
        }
    }
    float *o = (float *)(b.cpu + OFF_O);
    fprintf(stderr, "check out[0]=%g (expect 512 for stream kernels)\n", o[0]);
    ds4_asahi_buffer_free(g, &b);
    ds4_asahi_close(g);
    return 0;
}
