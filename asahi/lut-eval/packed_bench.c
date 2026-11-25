/* Compare identical Q2 weights and activations, before and after lossless
 * repacking. Every timed lookup dispatch includes its own table build. */
#include "ds4_asahi.h"
#include <assert.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "pack_q2.h"

enum { COLS = 2048, ROWS = 4096, REPS = 64 };
static uint32_t state = 717;
static uint32_t random32(void) {
    state ^= state << 13;
    state ^= state >> 17;
    return state ^= state << 5;
}

static void check_and_time(ds4_asahi *gpu, unsigned rows, bool timing) {
    size_t expert = (size_t)rows * (COLS / 256) * 84;
    ds4_asahi_buffer data, packed, input, table, out;
    assert(ds4_asahi_buffer_alloc(gpu, &data, 6*expert));
    assert(ds4_asahi_buffer_alloc(gpu, &packed, 6*expert));
    assert(ds4_asahi_buffer_alloc(gpu, &input, 6*COLS*sizeof(float)));
    assert(ds4_asahi_buffer_alloc(gpu, &table, 24*COLS*sizeof(float)));
    assert(ds4_asahi_buffer_alloc(gpu, &out, 3*rows*sizeof(float)));
    for (size_t i = 0; i < 6*expert; i++) data.cpu[i] = random32() >> 24;
    for (size_t i = 0; i < 6*expert; i += 84) {
        _Float16 dm[2] = { .0001f*(1+(random32()%30)), .0001f*(1+(random32()%20)) };
        memcpy(data.cpu+i+80, dm, sizeof(dm));
    }
    for (unsigned i = 0; i < 6*COLS; i++)
        ((float *)input.cpu)[i] = (int32_t)random32() * 0x1p-31f;
    for (unsigned e = 0; e < 6; e++)
        pack_q2_rows(packed.cpu+e*expert, data.cpu+e*expert, rows, COLS);

    const char *names[] = {"base", "shuffle", "packed"};
    const enum ds4_asahi_op ops[] = {AG_FP_MOE_DOWN, AG_FP_MOE_DOWN_LUT_SHUFFLE, AG_FP_MOE_DOWN_LUT_PACKED};
    ds4_asahi_args prep = {.p={table.va,0,input.va}, .n={24*COLS,0}};
    for (unsigned block = 0; block < (timing ? 13u : 1u); block++) {
        for (unsigned j = 0; j < 3; j++) {
            /* Rotate the three arms and reverse every three rounds. */
            unsigned arm = (block + (block/3%2 ? 2-j : j)) % 3;
            ds4_asahi_args dot = {.p={out.va+arm*rows*sizeof(float),0,input.va}, .n={COLS,rows}};
            if (arm) dot.p[17] = table.va;
            for (unsigned e = 0; e < 6; e++)
                dot.p[4+e] = (arm==2 ? packed.va : data.va) + e*expert;
            ds4_asahi_profile_begin(gpu);
            assert(ds4_asahi_batch_begin(gpu));
            for (unsigned i = 0; i < (timing ? REPS : 1); i++) {
                if (arm) assert(ds4_asahi_dispatch(gpu, AG_MOE_LUT_PREPARE, &prep, prep.n[0]));
                assert(ds4_asahi_dispatch(gpu, ops[arm], &dot, rows));
            }
            assert(ds4_asahi_batch_end(gpu));
            fprintf(stderr, "packed arm=%s rows=%u block=%u reps=%u\n",
                    names[arm], rows, block, timing ? REPS : 1);
            ds4_asahi_profile_end(gpu, block);
        }
    }
    float *v = (float *)out.cpu;
    assert(memcmp(v+rows, v+2*rows, rows*sizeof(float)) == 0);
    double error = 0, norm = 0;
    for (unsigned i = 0; i < rows; i++) {
        double delta = (double)v[i] - v[2*rows+i];
        error += delta * delta;
        norm += (double)v[i] * v[i];
    }
    double rel = sqrt(error/norm);
    assert(rel < 1e-5);
    printf("rows=%u packed and original-layout lookup bit-identical, relative L2 vs baseline %.6g\n", rows, rel);
    ds4_asahi_buffer_free(gpu, &out);
    ds4_asahi_buffer_free(gpu, &table);
    ds4_asahi_buffer_free(gpu, &input);
    ds4_asahi_buffer_free(gpu, &packed);
    ds4_asahi_buffer_free(gpu, &data);
}

int main(void) {
    unsetenv("DS4_ASAHI_MOE_LUT");
    setenv("DS4_ASAHI_PROFILE", "1", 1);
    int fd = open("/dev/zero", O_RDONLY);
    assert(fd >= 0);
    char error[256];
    ds4_asahi *gpu = ds4_asahi_open(fd, 32u << 20, 64u << 20, error, sizeof(error));
    if (!gpu) { fprintf(stderr, "%s\n", error); return 1; }
    check_and_time(gpu, 67, false);
    check_and_time(gpu, ROWS, true);
    ds4_asahi_close(gpu);
    close(fd);
}
