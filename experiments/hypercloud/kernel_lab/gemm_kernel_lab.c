#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_seconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static int64_t *alloc_matrix(size_t n) {
    size_t bytes = n * n * sizeof(int64_t);
    size_t rounded = (bytes + 63u) & ~(size_t)63u;
    return (int64_t *)aligned_alloc(64u, rounded);
}

static void init_inputs(int64_t *a, int64_t *b, size_t n) {
    for (size_t i = 0; i < n * n; ++i) {
        a[i] = (int64_t)((i * 17u + (i >> 3u) * 7u + 3u) % 19u) - 9;
        b[i] = (int64_t)((i * 11u + (i >> 2u) * 5u + 7u) % 23u) - 11;
    }
}

static void gemm_reference(const int64_t *a, const int64_t *b,
                           int64_t *c, size_t n) {
    memset(c, 0, n * n * sizeof(*c));
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) {
            int64_t sum = 0;
            for (size_t k = 0; k < n; ++k)
                sum += a[i * n + k] * b[k * n + j];
            c[i * n + j] = sum;
        }
}

static void gemm_blocked(const int64_t *a, const int64_t *b,
                         int64_t *c, size_t n, size_t tile) {
    memset(c, 0, n * n * sizeof(*c));
    for (size_t ii = 0; ii < n; ii += tile)
        for (size_t kk = 0; kk < n; kk += tile)
            for (size_t jj = 0; jj < n; jj += tile) {
                size_t i_end = ii + tile < n ? ii + tile : n;
                size_t k_end = kk + tile < n ? kk + tile : n;
                size_t j_end = jj + tile < n ? jj + tile : n;
                for (size_t i = ii; i < i_end; ++i)
                    for (size_t k = kk; k < k_end; ++k) {
                        int64_t av = a[i * n + k];
                        for (size_t j = jj; j < j_end; ++j)
                            c[i * n + j] += av * b[k * n + j];
                    }
            }
}

static uint64_t checksum(const int64_t *values, size_t count) {
    uint64_t h = UINT64_C(1469598103934665603);
    for (size_t i = 0; i < count; ++i) {
        h ^= (uint64_t)values[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

int main(int argc, char **argv) {
    size_t n = 256u, tile = 32u, repeats = 3u;
    if (argc > 1) n = (size_t)strtoull(argv[1], NULL, 10);
    if (argc > 2) tile = (size_t)strtoull(argv[2], NULL, 10);
    if (argc > 3) repeats = (size_t)strtoull(argv[3], NULL, 10);
    if (n < 16u || n > 1024u || tile < 4u || tile > 256u ||
        repeats < 1u || repeats > 9u) {
        fprintf(stderr, "usage: %s [size 16..1024] [tile 4..256] [repeats 1..9]\n", argv[0]);
        return 2;
    }

    int64_t *a = alloc_matrix(n), *b = alloc_matrix(n);
    int64_t *reference = alloc_matrix(n), *candidate = alloc_matrix(n);
    if (!a || !b || !reference || !candidate) {
        fprintf(stderr, "allocation failed for matrix size %zu\n", n);
        free(a); free(b); free(reference); free(candidate);
        return 3;
    }
    init_inputs(a, b, n);

    double ref_start = now_seconds();
    gemm_reference(a, b, reference, n);
    double ref_seconds = now_seconds() - ref_start;
    uint64_t expected = checksum(reference, n * n);

    double best_blocked = 1e30, total_blocked = 0.0;
    for (size_t r = 0; r < repeats; ++r) {
        double start = now_seconds();
        gemm_blocked(a, b, candidate, n, tile);
        double elapsed = now_seconds() - start;
        if (memcmp(reference, candidate, n * n * sizeof(*reference)) != 0) {
            fprintf(stderr, "correctness mismatch on blocked repetition %zu\n", r);
            free(a); free(b); free(reference); free(candidate);
            return 4;
        }
        if (elapsed < best_blocked) best_blocked = elapsed;
        total_blocked += elapsed;
    }
    uint64_t actual = checksum(candidate, n * n);
    if (actual != expected) {
        fprintf(stderr, "checksum mismatch\n");
        free(a); free(b); free(reference); free(candidate);
        return 5;
    }

    double operations = 2.0 * (double)n * (double)n * (double)n;
    printf("{\"size\":%zu,\"tile\":%zu,\"repeats\":%zu,"
           "\"reference_seconds\":%.9f,\"blocked_best_seconds\":%.9f,"
           "\"blocked_mean_seconds\":%.9f,\"reference_gops\":%.6f,"
           "\"blocked_best_gops\":%.6f,\"checksum\":\"%016" PRIx64 "\","
           "\"correct\":true}\n",
           n, tile, repeats, ref_seconds, best_blocked,
           total_blocked / (double)repeats,
           operations / ref_seconds / 1e9,
           operations / best_blocked / 1e9, expected);
    free(a); free(b); free(reference); free(candidate);
    return 0;
}
