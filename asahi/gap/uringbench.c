/* Latency of one layer's worth of missing expert reads through io_uring.
 * usage: uringbench FILE BATCH_MIB PIECE_KIB ROUNDS [noasync] */
#define _GNU_SOURCE
#include <fcntl.h>
#include <liburing.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <drm/asahi_drm.h>
#include <xf86drm.h>
static char *gem_buffer(uint64_t bytes) {
    for (int i = 128; i < 144; i++) {
        char path[64]; snprintf(path, sizeof(path), "/dev/dri/renderD%d", i);
        int fd = open(path, O_RDWR); if (fd < 0) continue;
        drmVersionPtr v = drmGetVersion(fd); int ok = v && !strcmp(v->name, "asahi"); if (v) drmFreeVersion(v);
        if (!ok) { close(fd); continue; }
        struct drm_asahi_gem_create c = {.size = bytes, .flags = DRM_ASAHI_GEM_WRITEBACK};
        if (ioctl(fd, DRM_IOCTL_ASAHI_GEM_CREATE, &c)) { perror("gem"); exit(1); }
        struct drm_asahi_gem_mmap_offset m = {.handle = c.handle};
        if (ioctl(fd, DRM_IOCTL_ASAHI_GEM_MMAP_OFFSET, &m)) { perror("mmap off"); exit(1); }
        char *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, m.offset);
        if (p == MAP_FAILED) { perror("mmap"); exit(1); }
        memset(p, 0, bytes); return p;
    }
    fprintf(stderr, "no asahi\n"); exit(1);
}

static double now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
int main(int argc, char **argv) {
    if (argc < 5) return 2;
    int fd = open(argv[1], O_RDONLY | (getenv("DIRECT") ? O_DIRECT : 0));
    uint64_t batch = strtoull(argv[2], 0, 10) << 10, piece = strtoull(argv[3], 0, 10) << 10;
    unsigned rounds = atoi(argv[4]); int async = argc < 6;
    uint64_t size = lseek(fd, 0, SEEK_END);
    char *buf; if (getenv("GEM")) buf = gem_buffer(batch); else { if (posix_memalign((void **)&buf, 16384, batch)) return 1; memset(buf, 0, batch); }
    struct io_uring ring; io_uring_queue_init(1024, &ring, 0);
    srand(time(0)); double total = 0, worst = 0;
    for (unsigned r = 0; r < rounds; r++) {
        uint64_t base = (((uint64_t)rand() << 31 | rand()) % (size - batch)) & ~16383ull;
        posix_fadvise(fd, base, batch, POSIX_FADV_DONTNEED);
        double t0 = now(); unsigned n = 0;
        for (uint64_t off = 0; off < batch; off += piece, n++) {
            struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
            uint64_t at = getenv("SCATTER") ? ((((uint64_t)rand() << 31 | rand()) % (size - piece)) & ~16383ull) : base + off; if (getenv("SCATTER")) posix_fadvise(fd, at, piece, POSIX_FADV_DONTNEED); io_uring_prep_read(sqe, fd, buf + off, piece, at);
            if (async) sqe->flags |= IOSQE_ASYNC;
        }
        io_uring_submit(&ring);
        for (unsigned i = 0; i < n; i++) {
            struct io_uring_cqe *cqe; io_uring_wait_cqe(&ring, &cqe);
            if (cqe->res < 0) { fprintf(stderr, "err %d\n", cqe->res); return 1; }
            io_uring_cqe_seen(&ring, cqe);
        }
        double dt = now() - t0; total += dt; if (dt > worst) worst = dt;
    }
    printf("%s batch=%lluMiB piece=%lluKiB: avg %.2f ms (%.2f GB/s), worst %.2f ms\n",
           async ? "async" : "inline", (unsigned long long)(batch >> 20), (unsigned long long)(piece >> 10),
           total * 1e3 / rounds, batch * (double)rounds / total / 1e9, worst * 1e3);
    return 0;
}
