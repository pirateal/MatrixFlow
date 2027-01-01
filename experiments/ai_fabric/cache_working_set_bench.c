#define _GNU_SOURCE
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    const size_t max_bytes = argc > 1 ? (size_t)strtoull(argv[1], NULL, 10) : (size_t)256 << 20;
    const size_t sizes[] = { 16<<10, 32<<10, 64<<10, 128<<10, 256<<10, 512<<10,
                             1<<20, 2<<20, 4<<20, 8<<20, 16<<20, 32<<20,
                             64<<20, 128<<20, 256<<20 };
    const size_t count = sizeof(sizes)/sizeof(sizes[0]);
    volatile uint64_t sink = 0;
    for (size_t si=0; si<count; ++si) {
        size_t bytes = sizes[si];
        if (bytes > max_bytes) continue;
        size_t n = bytes / sizeof(uint64_t);
        uint64_t *a = NULL;
        if (posix_memalign((void **)&a, 64, n*sizeof(uint64_t)) != 0) {
            fprintf(stderr, "allocation failed at %zu bytes: %s\n", bytes, strerror(errno));
            return 2;
        }
        for (size_t i=0; i<n; ++i) a[i] = (uint64_t)(i*0x9e3779b97f4a7c15ULL + 17);
        const int reps = bytes <= (1<<20) ? 2000 : bytes <= (8<<20) ? 500 : bytes <= (32<<20) ? 200 : 80;
        uint64_t sum=0;
        double t0=now_s();
        for (int r=0; r<reps; ++r) {
            uint64_t local=0;
            for (size_t i=0; i<n; i+=8) {
                local += a[i] + a[i+1] + a[i+2] + a[i+3] + a[i+4] + a[i+5] + a[i+6] + a[i+7];
            }
            sum ^= local + (uint64_t)r;
        }
        double elapsed=now_s()-t0;
        sink ^= sum;
        double gbps=((double)bytes*(double)reps)/(elapsed*1e9);
        printf("{\"working_set_bytes\":%zu,\"repetitions\":%d,\"elapsed_seconds\":%.9f,\"read_GB_per_s\":%.4f,\"checksum\":%" PRIu64 "}\n",
               bytes,reps,elapsed,gbps,(uint64_t)sum);
        free(a);
    }
    fprintf(stderr, "sink=%" PRIu64 "\n", (uint64_t)sink);
    return 0;
}
