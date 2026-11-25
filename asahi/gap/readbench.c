/* Uncached SSD read throughput for expert-sized ranges.
 * usage: readbench FILE CHUNK_MIB COUNT THREADS [direct]
 * Drops each range from the page cache first (POSIX_FADV_DONTNEED), then
 * reads COUNT random CHUNK-sized, 16 KiB-aligned ranges with THREADS workers. */
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static int fd;
static uint64_t chunk, size;
static unsigned count, next;
static uint64_t *offs;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;

static double now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static void *worker(void *arg) {
    (void)arg;
    void *buf; if (posix_memalign(&buf, 16384, chunk)) return NULL;
    for (;;) {
        pthread_mutex_lock(&mu); unsigned i = next++; pthread_mutex_unlock(&mu);
        if (i >= count) break;
        uint64_t done = 0;
        while (done < chunk) {
            ssize_t n = pread(fd, (char *)buf + done, chunk - done, offs[i] + done);
            if (n <= 0) { perror("pread"); exit(1); }
            done += n;
        }
    }
    free(buf); return NULL;
}
int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage\n"); return 2; }
    chunk = strtoull(argv[2], 0, 10) << 20; count = atoi(argv[3]);
    unsigned threads = atoi(argv[4]); int direct = argc > 5;
    fd = open(argv[1], O_RDONLY | (direct ? O_DIRECT : 0));
    if (fd < 0) { perror("open"); return 1; }
    size = lseek(fd, 0, SEEK_END);
    offs = calloc(count, 8); srand(time(0));
    for (unsigned i = 0; i < count; i++) {
        uint64_t r = ((uint64_t)rand() << 31 | rand()) % (size - chunk);
        offs[i] = r & ~16383ull;
        posix_fadvise(fd, offs[i], chunk, POSIX_FADV_DONTNEED);
    }
    pthread_t t[64]; double t0 = now();
    for (unsigned i = 0; i < threads; i++) pthread_create(&t[i], 0, worker, 0);
    for (unsigned i = 0; i < threads; i++) pthread_join(t[i], 0);
    double dt = now() - t0;
    printf("%s chunk=%lluMiB count=%u threads=%u: %.2f GB/s (%.1f ms per chunk avg)\n",
           direct ? "direct" : "buffered", (unsigned long long)(chunk >> 20), count, threads,
           chunk * (double)count / dt / 1e9, dt * 1e3 / count);
    return 0;
}
