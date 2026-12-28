#define _POSIX_C_SOURCE 200809L
#include "matrixflow_fp4_kernels.h"
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define PROFILE_COUNT 7
static const size_t profiles[PROFILE_COUNT] = {
    4u << 10, 16u << 10, 64u << 10, 256u << 10,
    1u << 20, 4u << 20, 16u << 20
};

static double monotonic_seconds(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) return 0.0;
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}
static double median3(double a, double b, double c) {
    if (a > b) { double t = a; a = b; b = t; }
    if (b > c) { double t = b; b = c; c = t; }
    if (a > b) b = a;
    return b;
}
static uint64_t checksum_bytes(const uint8_t *p, size_t n) {
    uint64_t h = UINT64_C(1469598103934665603);
    size_t i;
    for (i = 0; i < n; ++i) { h ^= p[i]; h *= UINT64_C(1099511628211); }
    return h;
}
int main(int argc, char **argv) {
    size_t target_bytes = 32u << 20;
    unsigned repeats = 3;
    int arg;
    mf_fp4_backend backends[4];
    size_t backend_count, k, p;
    uint8_t *a, *b, *sum, *carry;
    uint64_t all_checksums = 0;
    for (arg = 1; arg < argc; ++arg) {
        if (strcmp(argv[arg], "--target-bytes") == 0 && arg + 1 < argc)
            target_bytes = (size_t)strtoull(argv[++arg], NULL, 10);
        else if (strcmp(argv[arg], "--repeats") == 0 && arg + 1 < argc)
            repeats = (unsigned)strtoul(argv[++arg], NULL, 10);
        else {
            fprintf(stderr, "usage: %s [--target-bytes N] [--repeats 3]\n", argv[0]);
            return 2;
        }
    }
    if (target_bytes < (4u << 20) || repeats != 3) {
        fprintf(stderr, "target-bytes must be >= 4 MiB and repeats must equal 3\n");
        return 2;
    }
    backend_count = mf_fp4_available_backends(backends, 4);
    if (backend_count == 0 || backend_count > 4) return 3;
    a = (uint8_t *)aligned_alloc(64, profiles[PROFILE_COUNT - 1]);
    b = (uint8_t *)aligned_alloc(64, profiles[PROFILE_COUNT - 1]);
    sum = (uint8_t *)aligned_alloc(64, profiles[PROFILE_COUNT - 1]);
    carry = (uint8_t *)aligned_alloc(64, profiles[PROFILE_COUNT - 1]);
    if (a == NULL || b == NULL || sum == NULL || carry == NULL) {
        fprintf(stderr, "buffer allocation failed\n");
        free(a); free(b); free(sum); free(carry); return 1;
    }
    {
        uint32_t x = 0x9e3779b9u;
        size_t i;
        for (i = 0; i < profiles[PROFILE_COUNT - 1]; ++i) {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            a[i] = (uint8_t)x;
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            b[i] = (uint8_t)x;
        }
    }
    printf("{\"schema\":\"matrixflow-fp4-lane-simd-benchmark-v1\",\"repeats\":3,\"target_sum_bytes_per_repeat\":%zu,\"rate_basis\":\"two independent FP4 lane additions per packed byte; not DRAM bandwidth\",\"selected_backend\":\"%s\",\"backends\":[\n",
           target_bytes, mf_fp4_choose_backend().name);
    for (k = 0; k < backend_count; ++k) {
        printf("{\"backend\":\"%s\",\"profiles\":[\n", backends[k].name);
        for (p = 0; p < PROFILE_COUNT; ++p) {
            size_t n = profiles[p];
            uint64_t passes = (target_bytes + n - 1u) / n;
            uint64_t processed = (uint64_t)n * passes;
            double elapsed[3];
            uint64_t checksum = 0;
            unsigned r;
            backends[k].add_independent_lanes(a, b, sum, carry, n);
            for (r = 0; r < 3; ++r) {
                uint64_t q;
                double start = monotonic_seconds();
                for (q = 0; q < passes; ++q)
                    backends[k].add_independent_lanes(a, b, sum, carry, n);
                elapsed[r] = monotonic_seconds() - start;
                if (elapsed[r] <= 0.0) elapsed[r] = 1e-9;
                checksum ^= checksum_bytes(sum, n);
                checksum ^= checksum_bytes(carry, n);
            }
            {
                double seconds = median3(elapsed[0], elapsed[1], elapsed[2]);
                double lane_ops_per_second = (2.0 * (double)processed) / seconds;
                double ns_per_lane_op = (seconds * 1e9) / (2.0 * (double)processed);
                printf("%s{\"working_set_bytes_per_array\":%zu,\"total_a_b_sum_carry_working_set_bytes\":%zu,\"passes_per_repeat\":%" PRIu64 ",\"sum_bytes_per_repeat\":%" PRIu64 ",\"lane_adds_per_repeat\":%" PRIu64 ",\"median_seconds\":%.9f,\"logical_lane_Gops_per_s\":%.6f,\"ns_per_lane_add\":%.6f,\"checksum\":\"%016" PRIx64 "\"}",
                       p ? "," : "", n, n * 4u, passes, processed,
                       processed * 2u, seconds, lane_ops_per_second / 1e9,
                       ns_per_lane_op, checksum);
                all_checksums ^= checksum;
            }
        }
        printf("]}");
        if (k + 1 < backend_count) printf(",");
        printf("\n");
    }
    printf("],\"checksum_fold\":\"%016" PRIx64 "\"}\n", all_checksums);
    free(a); free(b); free(sum); free(carry);
    return 0;
}
