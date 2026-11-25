/* Firmware timing for the F16 projections used by native DS4 decode.
 * Alternate a 512-wide pair with the two pairs used at a ratio-4 layer.
 * Each "batch" device_ms sample covers 64 repetitions. Discard block zero. */
#include "ds4_asahi.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static bool projection(ds4_asahi *gpu, const ds4_asahi_buffer *buf,
                       unsigned width, bool indexer) {
    const uint64_t weights = buf->va + (indexer ? 16u << 20 : 0);
    const uint64_t output = buf->va + (21u << 20) + (indexer ? 8192 : 0);
    ds4_asahi_args args = {
        .p = {output, weights, buf->va + (20u << 20), 0, 0,
              output + 4096, weights + (uint64_t)width * 4096 * 2,
              buf->va + (22u << 20)},
        .n = {4096, width, 1, 0, width, 0, 1},
    };
    return ds4_asahi_dispatch(gpu, AG_FP_SMALL_DUAL, &args, 2 * width);
}

int main(void) {
    setenv("DS4_ASAHI_PROFILE", "1", 1);
    char error[256] = {0};
    int fd = open("/dev/zero", O_RDONLY);
    if (fd < 0) { perror("/dev/zero"); return 1; }
    ds4_asahi *gpu = ds4_asahi_open(fd, 32u << 20, 64u << 20, error, sizeof(error));
    if (!gpu) { fprintf(stderr, "%s\n", error); close(fd); return 1; }
    ds4_asahi_buffer buf = {0};
    bool ok = ds4_asahi_buffer_alloc(gpu, &buf, 24u << 20);
    if (ok) {
        _Float16 *weights = (_Float16 *)buf.cpu;
        for (unsigned i = 0; i < (20u << 20) / 2; i++)
            weights[i] = ((int)(i % 31) - 15) * 0.01f;
        float *input = (float *)(buf.cpu + (20u << 20));
        for (unsigned i = 0; i < 4096; i++)
            input[i] = ((int)(i % 17) - 8) * 0.003f;
    }
    for (unsigned block = 0; ok && block < 9; block++) {
        for (unsigned slot = 0; ok && slot < 2; slot++) {
            bool quad = (block + slot) % 2;
            ds4_asahi_profile_begin(gpu);
            ok = ds4_asahi_batch_begin(gpu);
            for (unsigned i = 0; ok && i < 64; i++) {
                ok = projection(gpu, &buf, quad ? 1024 : 512, false);
                if (ok && quad) ok = projection(gpu, &buf, 256, true);
            }
            if (!ds4_asahi_batch_end(gpu)) ok = false;
            fprintf(stderr, "compressor block=%u quad=%d repetitions=64\n", block, quad);
            ds4_asahi_profile_end(gpu, block);
        }
    }
    if (!ok) fprintf(stderr, "%s\n", ds4_asahi_error(gpu));
    if (buf.handle) ds4_asahi_buffer_free(gpu, &buf);
    ds4_asahi_close(gpu);
    close(fd);
    return ok ? 0 : 1;
}
