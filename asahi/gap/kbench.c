/* Firmware-timed microbenchmarks of the DS4 decode kernels at model shapes.
 * The "model" is /dev/zero, so cached weights are zero (kernel cost does not
 * depend on the values). Each sample is REPS dispatches in one batch.
 * usage: kbench [flash|gate|down|q8|all] [n_raw n_comp] */
#include "ds4_asahi.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define REPS 4
static ds4_asahi *gpu;
static ds4_asahi_buffer buf;
static unsigned nraw = 128, ncomp = 64;

static uint64_t at(uint64_t mib) { return buf.va + (mib << 20); }
static double ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

static bool flash(void) {
    ds4_asahi_args a = {.p = {at(0), at(9), at(10), at(11), 0, at(12)}, .n = {nraw, ncomp, 0, 128}};
    return ds4_asahi_dispatch(gpu, AG_FLASH_ATTN, &a, 64 * 32);
}
static bool merge(void) {
    ds4_asahi_args a = {.p = {at(13), at(0)}, .n = {256, 1}, .f = {1, 1, 0, 1}};
    return ds4_asahi_dispatch(gpu, AG_FLASH_MERGE, &a, 64);
}
static const uint64_t gate_bytes = 2048ull * 16 * 66, down_bytes = 4096ull * 8 * 84;
static unsigned rotate, calls;
static bool moe(void) {
    uint64_t off[3][6], expert = 2 * gate_bytes + down_bytes;
    unsigned base = rotate ? (calls++ * 6) % 140 : 0;
    for (unsigned e = 0; e < 6; e++) {
        uint64_t x = (base + e) * expert;
        off[0][e] = x; off[1][e] = x + gate_bytes; off[2][e] = x + 2 * gate_bytes;
    }
    return ds4_asahi_moe_device(gpu, off, 4096, 2048, 4096, at(20), at(21), at(22), at(23), 10.0f);
}
static bool gate(void) {
    ds4_asahi_args a = {.p = {at(21), 0, at(20), at(23)}, .n = {4096, 2048, 63}, .f = {10.0f}};
    for (unsigned e = 0; e < 12; e++) a.p[4 + e] = at(32) + e * gate_bytes;
    a.p[16] = at(25);
    return ds4_asahi_dispatch(gpu, AG_FP_MOE_GATE, &a, 6 * 2048);
}
static bool down(void) {
    ds4_asahi_args a = {.p = {at(22), 0, at(21), at(23)}, .n = {2048, 4096, 63}};
    for (unsigned e = 0; e < 6; e++) a.p[4 + e] = at(64) + e * down_bytes;
    return ds4_asahi_dispatch(gpu, AG_FP_MOE_DOWN, &a, 4096);
}
static bool q8(unsigned cols, unsigned rows) {
    return ds4_asahi_matvec_device(gpu, 8, 100ull << 20, cols, rows, at(20), 0, at(24));
}
static double gaps;
static void run(const char *name, bool (*fn)(void)) {
    double best = 1e9, best_wall = 0;
    for (unsigned block = 0; block < 6; block++) {
        ds4_asahi_profile_begin(gpu);
        double t0 = ms();
        bool ok = ds4_asahi_batch_begin(gpu);
        for (unsigned i = 0; ok && i < REPS; i++) {
            ok = fn();
            if (getenv("KFLUSH")) { ok = ok && ds4_asahi_flush(gpu); if (getenv("KSLEEP")) usleep(atoi(getenv("KSLEEP"))); }
            if (getenv("KGAP")) {
                ok = ok && ds4_asahi_flush(gpu);
                double end = ms() + atoi(getenv("KGAP")) / 1000.0;
                if (getenv("KALIVE")) {
                    unsigned n = atoi(getenv("KALIVE"));
                    while (ms() < end) { ds4_asahi_args f = {.p = {at(80)}, .n = {n}}; ds4_asahi_dispatch(gpu, AG_FILL, &f, n); ds4_asahi_flush(gpu); }
                } else while (ms() < end) usleep(50);
                gaps += atoi(getenv("KGAP")) / 1000.0;
            }
        }
        if (!ds4_asahi_batch_end(gpu)) ok = false;
        double wall = ms() - t0 - gaps; gaps = 0;
        fprintf(stderr, "KB %s\n", name); ds4_asahi_profile_end(gpu, block);
        if (!ok) { fprintf(stderr, "%s failed: %s\n", name, ds4_asahi_error(gpu)); exit(1); }
        /* profile_end prints device_ms; capture it from stderr is awkward, so
         * use wall time of the whole batch (one submission, GPU-bound). */
        if (block && wall < best) { best = wall; best_wall = wall; }
    }
    (void)best_wall;
    printf("%-8s %8.1f us/call (best of 5 batches of %d)\n", name, best * 1e3 / REPS, REPS);
}
static unsigned mm_tokens = 1024;
static bool mm_q8(void) {  /* 4096x4096 Q8 weights at model offset 100 MiB */
    return ds4_asahi_matmul_device(gpu, 8, 100ull << 20, 4096, 4096, mm_tokens, at(0), 4096, at(40), 4096);
}
static bool mm_moe(void) {  /* every token routes to the same six experts */
    static ds4_asahi_expert_offsets off[1024];
    uint64_t expert = 2 * gate_bytes + down_bytes;
    for (unsigned t = 0; t < mm_tokens; t++) for (unsigned e = 0; e < 6; e++) {
        off[t].part[0][e] = e * expert; off[t].part[1][e] = e * expert + gate_bytes; off[t].part[2][e] = e * expert + 2 * gate_bytes; }
    return ds4_asahi_moe_batch_device(gpu, off, mm_tokens, 4096, 2048, 4096, 24576, at(0), at(0) + 4096 * 4, at(0) + 4096 * 4 + 12288 * 4, at(90), 10.0f);
}
static bool q8_4096(void) { return q8(4096, 4096); }
static bool q8_qb(void) { return q8(1024, 32768); }

int main(int argc, char **argv) {
    setenv("DS4_ASAHI_PROFILE", "1", 1);
    const char *which = argc > 1 ? argv[1] : "all";
    if (argc > 3 && !strcmp(which, "flash")) { nraw = atoi(argv[2]); ncomp = atoi(argv[3]); }
    char error[256] = {0};
    int fd = open(getenv("KMODEL") ? getenv("KMODEL") : "/dev/zero", O_RDONLY);
    gpu = ds4_asahi_open(fd, 1ull << 30, 2ull << 30, error, sizeof(error));
    if (!gpu) { fprintf(stderr, "%s\n", error); return 1; }
    if (!ds4_asahi_buffer_alloc(gpu, &buf, 200u << 20)) { fprintf(stderr, "alloc\n"); return 1; }
    float *f = (float *)buf.cpu;
    for (unsigned i = 0; i < (32u << 20) / 4; i++) f[i] = ((int)(i % 37) - 18) * 0.01f;
    if (getenv("KMODEL")) { FILE *r = fopen("/dev/urandom", "rb"); fread(buf.cpu + (32u << 20), 1, 64u << 20, r); fclose(r);
        /* keep half scales finite: overwrite each block's leading half with 1/64 */
        for (uint64_t o = 0; o + 66 <= (32u << 20); o += 66) *(uint16_t *)(buf.cpu + (32u << 20) + o) = 0x2400;
        for (uint64_t o = 0; o + 84 <= (32u << 20); o += 84) { *(uint16_t *)(buf.cpu + (64u << 20) + o + 80) = 0x2400; *(uint16_t *)(buf.cpu + (64u << 20) + o + 82) = 0x2400; } }
    bool all = !strcmp(which, "all");
    if (all || !strcmp(which, "flash")) { run("flash", flash); run("merge", merge); }
    if (!strcmp(which, "moerot")) { rotate = 1; run("moe-rot", moe); }
    if (all || !strcmp(which, "moe")) { run("moe", moe); run("gate", gate); run("down", down); }
    if (!strcmp(which, "mm")) { if (argc > 2) mm_tokens = atoi(argv[2]); run("mm-q8", mm_q8); }
    if (!strcmp(which, "mmmoe")) { if (argc > 2) mm_tokens = atoi(argv[2]); run("mm-moe", mm_moe); }
    if (all || !strcmp(which, "q8")) { run("q8-4096", q8_4096); run("q8-qb", q8_qb); }
    ds4_asahi_buffer_free(gpu, &buf);
    ds4_asahi_close(gpu);
    return 0;
}
