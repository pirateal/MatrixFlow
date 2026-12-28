#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <inttypes.h>

#define PROFILE_COUNT 13
static const size_t profiles[PROFILE_COUNT] = {
    4u << 10, 8u << 10, 16u << 10, 32u << 10, 64u << 10,
    128u << 10, 256u << 10, 512u << 10, 1u << 20, 2u << 20,
    4u << 20, 8u << 20, 16u << 20
};

static double monotonic_seconds(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) return 0.0;
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

static uint32_t permute_index(uint32_t x, uint32_t mask) {
    /* Each operation is bijective modulo a power of two. */
    x ^= x << 13;
    x *= 0x9e3779b1u;
    x ^= x << 17;
    x *= 0x85ebca6bu;
    x ^= x << 5;
    return x & mask;
}

static uint64_t pointer_chase(volatile const uint32_t *next, uint32_t index, uint64_t accesses) {
    uint64_t i;
    for (i = 0; i < accesses; ++i) index = next[index];
    return ((uint64_t)index << 32) ^ accesses;
}

static uint64_t sequential_scan(const uint32_t *data, size_t count, uint64_t sweeps) {
    uint64_t sum = 0, pass;
    size_t i;
    for (pass = 0; pass < sweeps; ++pass)
        for (i = 0; i < count; ++i) sum += data[i];
    return sum;
}

static double median3(double a, double b, double c) {
    if (a > b) { double t = a; a = b; b = t; }
    if (b > c) { double t = b; b = c; c = t; }
    if (a > b) b = a;
    return b;
}

int main(int argc, char **argv) {
    uint64_t accesses = 250000;
    unsigned repeats = 3;
    int i;
    for (i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--accesses") == 0 && i + 1 < argc) accesses = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--repeats") == 0 && i + 1 < argc) repeats = (unsigned)strtoul(argv[++i], NULL, 10);
        else {
            fprintf(stderr, "usage: %s [--accesses N] [--repeats 3]\n", argv[0]);
            return 2;
        }
    }
    if (accesses < 1000 || repeats != 3) {
        fprintf(stderr, "accesses must be >= 1000 and repeats must equal 3\n");
        return 2;
    }
    printf("{\"schema\":\"matrixflow-cache-working-set-v1\",\"accesses_per_repeat\":%" PRIu64 ",\"repeats\":3,\"clock\":\"CLOCK_MONOTONIC\",\"pointer_type\":\"dependent_nonlinear_permutation_chain\",\"cycle_validation\":\"verified_full_cycle\",\"sequential_bytes_per_repeat_target\":%u,\"profiles\":[\n", accesses, 16u << 20);
    for (i = 0; i < PROFILE_COUNT; ++i) {
        size_t bytes = profiles[i];
        size_t count = bytes / sizeof(uint32_t);
        uint32_t *next = (uint32_t *)aligned_alloc(64, bytes);
        double latencies[3], bandwidths[3];
        uint64_t checksum = 0;
        uint64_t sweeps = (uint64_t)((16u << 20) / bytes);
        unsigned r;
        size_t j;
        if (next == NULL) {
            fprintf(stderr, "allocation failed for %zu bytes\n", bytes);
            return 1;
        }
        /* Link a full-cycle nonlinear permutation into one dependent-load chain. */
        for (j = 0; j < count; ++j) {
            uint32_t a = permute_index((uint32_t)j, (uint32_t)(count - 1u));
            uint32_t b = permute_index((uint32_t)(j + 1u), (uint32_t)(count - 1u));
            next[a] = b;
        }
        /* Exactly count dependent loads must return to node zero. */
        if (pointer_chase(next, 0u, (uint64_t)count) != (uint64_t)count) {
            fprintf(stderr, "permutation cycle validation failed for %zu bytes\n", bytes);
            free(next);
            return 1;
        }
        for (r = 0; r < 3; ++r) {
            double start = monotonic_seconds();
            checksum ^= pointer_chase(next, 0u, accesses);
            double elapsed = monotonic_seconds() - start;
            if (elapsed <= 0.0) elapsed = 1e-9;
            latencies[r] = (elapsed * 1e9) / (double)accesses;

            start = monotonic_seconds();
            checksum ^= sequential_scan(next, count, sweeps);
            elapsed = monotonic_seconds() - start;
            if (elapsed <= 0.0) elapsed = 1e-9;
            bandwidths[r] = ((double)bytes * (double)sweeps / elapsed) / 1e9;
        }
        printf("{\"working_set_bytes\":%zu,\"nodes\":%zu,\"pointer_chase_median_ns_per_load\":%.3f,\"sequential_median_GB_per_s\":%.3f,\"sequential_bytes_per_repeat\":%" PRIu64 ",\"checksum\":\"%016" PRIx64 "\"}%s\n",
            bytes, count, median3(latencies[0], latencies[1], latencies[2]),
            median3(bandwidths[0], bandwidths[1], bandwidths[2]),
            (uint64_t)bytes * sweeps, checksum, i + 1 == PROFILE_COUNT ? "" : ",");
        free(next);
    }
    puts("]}");
    return 0;
}
