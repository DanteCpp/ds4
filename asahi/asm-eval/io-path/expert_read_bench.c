/* Read-only microbenchmark of the ds4 Asahi expert-miss I/O pattern.
 * Reads random 16 KiB-aligned DeepSeek V4 Flash expert-sized ranges
 * (IQ2_XXS gate/up 2,162,688 B, Q2_K down 2,752,512 B) from the GGUF with
 * io_uring, either buffered (+IOSQE_ASYNC +POSIX_FADV_DONTNEED, exactly the
 * engine's path in ds4_asahi.c:submit_staged_reads/finish_read) or O_DIRECT.
 * Build: cc -O2 -o expert_read_bench expert_read_bench.c -luring
 */
#define _GNU_SOURCE
#include <liburing.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>

static const uint64_t GATE = 2162688, DOWN = 2752512, ALIGN = 16384;
static int fd_buf, fd_dir; static uint64_t fsize;
static struct io_uring ring;
static uint8_t *bufs[512];
static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint64_t rnd(void){ rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e3+t.tv_nsec/1e6; }
static uint64_t roff(uint64_t len){ uint64_t lo = 1ull<<30, hi = fsize - len - ALIGN; return (lo + rnd() % (hi - lo)) & ~(ALIGN-1); }

/* Submit n reads (len[i], off[i]) into bufs[i] with chunk splitting; wait all. */
static double batch(int direct, int n, const uint64_t *off, const uint64_t *len, uint64_t chunk) {
    int fd = direct ? fd_dir : fd_buf; unsigned sq = 0, inflight = 0;
    double t0 = now();
    for (int i = 0; i < n; i++) {
        for (uint64_t p = 0; p < len[i]; p += chunk) {
            uint64_t l = len[i] - p < chunk ? len[i] - p : chunk;
            struct io_uring_sqe *s = io_uring_get_sqe(&ring);
            if (!s) { io_uring_submit(&ring); s = io_uring_get_sqe(&ring); }
            io_uring_prep_read(s, fd, bufs[i] + p, l, off[i] + p);
            if (!direct) s->flags |= IOSQE_ASYNC;
            sq++; inflight++;
        }
    }
    io_uring_submit(&ring);
    while (inflight) {
        struct io_uring_cqe *c; if (io_uring_wait_cqe(&ring, &c)) { perror("wait"); exit(1); }
        if (c->res < 0) { fprintf(stderr, "read err %d\n", c->res); exit(1); }
        io_uring_cqe_seen(&ring, c); inflight--;
    }
    double t = now() - t0;
    if (!direct) for (int i = 0; i < n; i++) posix_fadvise(fd_buf, off[i], len[i], POSIX_FADV_DONTNEED);
    (void)sq; return t;
}
static int cmpd(const void *a, const void *b){ double x=*(double*)a,y=*(double*)b; return x<y?-1:x>y; }
static void report(const char *name, double *t, int n, double bytes) {
    qsort(t, n, sizeof(double), cmpd); double s = 0; for (int i = 0; i < n; i++) s += t[i];
    printf("%-44s n=%3d mean=%7.3f ms p50=%7.3f p90=%7.3f  %6.2f GiB/s (mean)\n", name, n, s/n, t[n/2], t[(n*9)/10], bytes/(s/n/1e3)/1073741824.0);
}
int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s gguf [reps]\n", argv[0]); return 1; }
    int reps = argc > 2 ? atoi(argv[2]) : 20;
    fd_buf = open(argv[1], O_RDONLY); fd_dir = open(argv[1], O_RDONLY | O_DIRECT);
    if (fd_buf < 0 || fd_dir < 0) { perror("open"); return 1; }
    struct stat st; fstat(fd_buf, &st); fsize = st.st_size;
    if (io_uring_queue_init(512, &ring, 0)) { perror("ring"); return 1; }
    for (int i = 0; i < 512; i++) if (posix_memalign((void**)&bufs[i], ALIGN, DOWN)) return 1;
    for (int i = 0; i < 512; i++) memset(bufs[i], 0, DOWN);
    uint64_t off[512], len[512]; double t[256];
    const char *mode[2] = {"buffered+ASYNC+DONTNEED", "O_DIRECT"};
    for (int d = 0; d < 2; d++) {
        /* A: single-range QD1 latency */
        for (int r = 0; r < reps*2; r++) { len[0] = GATE; off[0] = roff(GATE); t[r] = batch(d, 1, off, len, GATE); }
        char nm[96]; snprintf(nm, sizeof nm, "%s 1x gate range QD1", mode[d]); report(nm, t, reps*2, GATE);
        /* B: per-layer batches of k missing experts (3 ranges each) */
        int ks[] = {1, 2, 3, 6};
        for (unsigned ki = 0; ki < 4; ki++) {
            int k = ks[ki], n = 3*k;
            for (int r = 0; r < reps; r++) {
                for (int i = 0; i < n; i++) { len[i] = (i%3==2) ? DOWN : GATE; off[i] = roff(len[i]); }
                t[r] = batch(d, n, off, len, DOWN);
            }
            snprintf(nm, sizeof nm, "%s layer batch %d expert(s) whole", mode[d], k);
            report(nm, t, reps, k*(2.0*GATE+DOWN));
            { /* split into 512 KiB chunks (more parallel requests) */
                for (int r = 0; r < reps; r++) {
                    for (int i = 0; i < n; i++) { len[i] = (i%3==2) ? DOWN : GATE; off[i] = roff(len[i]); }
                    t[r] = batch(d, n, off, len, 524288);
                }
                snprintf(nm, sizeof nm, "%s layer batch %d expert(s) 512K", mode[d], k);
                report(nm, t, reps, k*(2.0*GATE+DOWN));
            }
        }
        /* C: bulk throughput: 43 experts (one token's worth at 32 GiB) in one go */
        for (int r = 0; r < reps/4 + 1; r++) {
            int n = 129; for (int i = 0; i < n; i++) { len[i] = (i%3==2) ? DOWN : GATE; off[i] = roff(len[i]); }
            t[r] = batch(d, n, off, len, d ? 524288 : DOWN);
        }
        snprintf(nm, sizeof nm, "%s 43 experts all at once", mode[d]);
        report(nm, t, reps/4 + 1, 43*(2.0*GATE+DOWN));
    }
    return 0;
}
