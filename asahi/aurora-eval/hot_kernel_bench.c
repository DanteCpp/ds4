/* aurora-eval: firmware timing of the decode-hot matvec kernels at DS4 Flash
 * shapes (n_embd 4096, n_ff_exp 2048), modelled on
 * speed-bench/asahi_compressor_bench.c. Weights are synthetic but finite.
 * Each block = one submission of 64 back-to-back dispatches of one op;
 * ops rotate inside each block round; block 0 is warm-up. Parse
 * "hot op=<name> block=<b>" followed by the "op=batch ... device_ms=" line. */
#include "ds4_asahi.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#define __device__ static
#define __constant__ const
#include "ds4_iq2_tables_cuda.inc"

enum { C = 4096, H = 2048, R = 4096, REPS = 64, BLOCKS = 9 };
#define MB (1ull << 20)
/* layout inside one buffer */
#define OFF_TABLES   (0)
#define OFF_X        (1 * MB)
#define OFF_ROUTE    (1 * MB + 65536)
#define OFF_MID      (2 * MB)
#define OFF_OUT      (3 * MB)
#define OFF_GATE     (4 * MB)                  /* 12 x H x C/256*66 = 24.75 MiB */
#define OFF_DOWN     (30 * MB)                 /* 6 x R x H/256*84 = 15.75 MiB */
#define OFF_Q8       (47 * MB)                 /* R x C/32*34     = 17 MiB */
#define OFF_F16      (65 * MB)                 /* 1024 x C x 2   = 8 MiB */
#define BUF_BYTES    (74 * MB)

static unsigned rng = 12345;
static unsigned rnd(void) { rng = rng * 1664525u + 1013904223u; return rng; }
static void fill_blocks(unsigned char *p, size_t bytes, unsigned bs, unsigned doff, unsigned moff) {
    for (size_t i = 0; i < bytes; i++) p[i] = rnd() >> 24;
    for (size_t j = 0; j + bs <= bytes; j += bs) {
        _Float16 d = .003f; memcpy(p + j + doff, &d, 2);
        if (moff) { d = .0005f; memcpy(p + j + moff, &d, 2); }
    }
}

int main(void) {
    setenv("DS4_ASAHI_PROFILE", "1", 1);
    char error[256] = {0};
    int fd = open("/dev/zero", O_RDONLY);
    if (fd < 0) { perror("/dev/zero"); return 1; }
    ds4_asahi *gpu = ds4_asahi_open(fd, 32u << 20, 64u << 20, error, sizeof(error));
    if (!gpu) { fprintf(stderr, "%s\n", error); return 1; }
    ds4_asahi_buffer b = {0};
    if (!ds4_asahi_buffer_alloc(gpu, &b, BUF_BYTES)) { fprintf(stderr, "alloc: %s\n", ds4_asahi_error(gpu)); return 1; }
    const size_t gate_bytes = (size_t)H * (C / 256) * 66, down_bytes = (size_t)R * (H / 256) * 84;
    memcpy(b.cpu + OFF_TABLES, cuda_iq2xxs_grid, 2048);
    memcpy(b.cpu + OFF_TABLES + 2048, cuda_ksigns_iq2xs, 128);
    float *x = (float *)(b.cpu + OFF_X), *route = (float *)(b.cpu + OFF_ROUTE), *mid = (float *)(b.cpu + OFF_MID);
    for (unsigned i = 0; i < C; i++) x[i] = ((int)(i % 17) - 8) * 0.03f;
    for (unsigned e = 0; e < 6; e++) route[e] = .07f * (e + 1);
    for (unsigned i = 0; i < 6 * H; i++) mid[i] = ((int)(i % 13) - 6) * 0.01f;
    fill_blocks(b.cpu + OFF_GATE, 12 * gate_bytes, 66, 0, 0);
    fill_blocks(b.cpu + OFF_DOWN, 6 * down_bytes, 84, 80, 82);
    fill_blocks(b.cpu + OFF_Q8, (size_t)R * (C / 32) * 34, 34, 0, 0);
    _Float16 *f16 = (_Float16 *)(b.cpu + OFF_F16);
    for (unsigned i = 0; i < 1024u * C; i++) f16[i] = ((int)(i % 31) - 15) * 0.01f;

    const char *names[] = {"fp-moe-gate", "fp-moe-down", "fp-q8", "fp-iq2", "fp-small"};
    const unsigned nops = sizeof(names) / sizeof(names[0]);
    bool ok = true;
    for (unsigned block = 0; ok && block < BLOCKS; block++) {
        for (unsigned k = 0; ok && k < nops; k++) {
            unsigned op = (k + block) % nops; /* rotate op order per block */
            ds4_asahi_args args = {0};
            enum ds4_asahi_op id; unsigned threads;
            switch (op) {
            case 0:
                args = (ds4_asahi_args){.p = {b.va + OFF_MID, 0, b.va + OFF_X, b.va + OFF_ROUTE}, .n = {C, H, 63}, .f = {10}};
                args.p[16] = b.va + OFF_TABLES;
                for (unsigned i = 0; i < 12; i++) args.p[4 + i] = b.va + OFF_GATE + i * gate_bytes;
                id = AG_FP_MOE_GATE; threads = 6 * H; break;
            case 1:
                args = (ds4_asahi_args){.p = {b.va + OFF_OUT, 0, b.va + OFF_MID}, .n = {H, R}};
                for (unsigned i = 0; i < 6; i++) args.p[4 + i] = b.va + OFF_DOWN + i * down_bytes;
                id = AG_FP_MOE_DOWN; threads = R; break;
            case 2:
                args = (ds4_asahi_args){.p = {b.va + OFF_OUT, b.va + OFF_Q8, b.va + OFF_X, 0, 0}, .n = {C, R}};
                id = AG_FP_Q8; threads = R; break;
            case 3:
                args = (ds4_asahi_args){.p = {b.va + OFF_OUT, b.va + OFF_GATE, b.va + OFF_X, 0, b.va + OFF_TABLES}, .n = {C, H}};
                id = AG_FP_IQ2; threads = H; break;
            default:
                args = (ds4_asahi_args){.p = {b.va + OFF_OUT, b.va + OFF_F16, b.va + OFF_X}, .n = {C, 1024, 1}};
                id = AG_FP_SMALL; threads = 1024; break;
            }
            ds4_asahi_profile_begin(gpu);
            ok = ds4_asahi_batch_begin(gpu);
            for (unsigned i = 0; ok && i < REPS; i++) ok = ds4_asahi_dispatch(gpu, id, &args, threads);
            if (!ds4_asahi_batch_end(gpu)) ok = false;
            fprintf(stderr, "hot op=%s block=%u repetitions=%u\n", names[op], block, REPS);
            ds4_asahi_profile_end(gpu, block);
        }
    }
    if (!ok) fprintf(stderr, "%s\n", ds4_asahi_error(gpu));
    /* checksum so A/B can confirm identical outputs */
    double sum = 0; const float *o = (const float *)(b.cpu + OFF_OUT);
    for (unsigned i = 0; i < R; i++) sum += o[i];
    double msum = 0; for (unsigned i = 0; i < 6 * H; i++) msum += mid[i];
    fprintf(stderr, "checksum out=%.9g mid=%.9g\n", sum, msum);
    ds4_asahi_buffer_free(gpu, &b);
    ds4_asahi_close(gpu);
    close(fd);
    return ok ? 0 : 1;
}
