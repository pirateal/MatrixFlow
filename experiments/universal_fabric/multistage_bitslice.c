#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <inttypes.h>
#include <time.h>

#define LANES 64u
#define WIDTH 8u
static volatile uint64_t sink;

static uint64_t now_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) return 0;
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}
static unsigned popcount64(uint64_t x) {
    return (unsigned)__builtin_popcountll((unsigned long long)x);
}
static uint64_t rng_next(uint64_t *x) {
    *x ^= *x << 13; *x ^= *x >> 7; *x ^= *x << 17; return *x;
}

/* Each plane holds one bit from each of 64 independent 8-bit additions. */
static void add8_bitslice(const uint64_t a[WIDTH], const uint64_t b[WIDTH],
                          uint64_t carry_in, uint64_t sum[WIDTH],
                          uint64_t *carry_out) {
    uint64_t c = carry_in;
    for (unsigned bit = 0; bit < WIDTH; ++bit) {
        uint64_t p = a[bit] ^ b[bit];
        sum[bit] = p ^ c;
        c = (a[bit] & b[bit]) | (p & c);
    }
    *carry_out = c;
}
static uint64_t checksum_bitslice(const uint64_t sum[WIDTH], uint64_t carry) {
    uint64_t total = (uint64_t)popcount64(carry) << 8;
    for (unsigned bit = 0; bit < WIDTH; ++bit)
        total += (uint64_t)popcount64(sum[bit]) << bit;
    return total;
}
static int exhaustive_test(void) {
    const size_t batches = 2048; /* 131,072 lane cases */
    uint64_t a[WIDTH], b[WIDTH], ci = 0, sum[WIDTH], co;
    for (size_t batch = 0; batch < batches; ++batch) {
        for (unsigned bit = 0; bit < WIDTH; ++bit) a[bit] = b[bit] = 0;
        ci = 0;
        for (unsigned lane = 0; lane < LANES; ++lane) {
            size_t index = batch * LANES + lane;
            unsigned av = (unsigned)(index / 512u);
            unsigned bv = (unsigned)((index / 2u) % 256u);
            unsigned cv = (unsigned)(index & 1u);
            for (unsigned bit = 0; bit < WIDTH; ++bit) {
                if ((av >> bit) & 1u) a[bit] |= UINT64_C(1) << lane;
                if ((bv >> bit) & 1u) b[bit] |= UINT64_C(1) << lane;
            }
            if (cv) ci |= UINT64_C(1) << lane;
        }
        add8_bitslice(a, b, ci, sum, &co);
        for (unsigned lane = 0; lane < LANES; ++lane) {
            unsigned av = 0, bv = 0;
            for (unsigned bit = 0; bit < WIDTH; ++bit) {
                av |= (unsigned)((a[bit] >> lane) & 1u) << bit;
                bv |= (unsigned)((b[bit] >> lane) & 1u) << bit;
            }
            unsigned expected = av + bv + (unsigned)((ci >> lane) & 1u);
            unsigned got = (unsigned)((co >> lane) & 1u) << 8;
            for (unsigned bit = 0; bit < WIDTH; ++bit)
                got |= (unsigned)((sum[bit] >> lane) & 1u) << bit;
            if (got != expected) {
                fprintf(stderr, "exhaustive mismatch batch=%zu lane=%u\n", batch, lane);
                return 1;
            }
        }
    }
    puts("PASS exhaustive 8-bit addition: 131,072 input combinations");
    return 0;
}
static int randomized_test(void) {
    uint64_t seed = UINT64_C(0x4d595df4d0f33173);
    for (unsigned batch = 0; batch < 10000; ++batch) {
        uint64_t a[WIDTH], b[WIDTH], s[WIDTH], ci = rng_next(&seed), co;
        for (unsigned bit = 0; bit < WIDTH; ++bit) {
            a[bit] = rng_next(&seed); b[bit] = rng_next(&seed);
        }
        add8_bitslice(a, b, ci, s, &co);
        for (unsigned lane = 0; lane < LANES; ++lane) {
            unsigned av = 0, bv = 0;
            for (unsigned bit = 0; bit < WIDTH; ++bit) {
                av |= (unsigned)((a[bit] >> lane) & 1u) << bit;
                bv |= (unsigned)((b[bit] >> lane) & 1u) << bit;
            }
            unsigned expected = av + bv + (unsigned)((ci >> lane) & 1u);
            unsigned got = (unsigned)((co >> lane) & 1u) << 8;
            for (unsigned bit = 0; bit < WIDTH; ++bit)
                got |= (unsigned)((s[bit] >> lane) & 1u) << bit;
            if (got != expected) return 2;
        }
    }
    puts("PASS 640,000 randomized 8-bit lane additions");
    return 0;
}
static double bench_scalar(const uint8_t *a, const uint8_t *b,
                           const uint8_t *ci, size_t count, unsigned reps) {
    uint64_t acc = 0, start = now_ns();
    for (unsigned r = 0; r < reps; ++r)
        for (size_t i = 0; i < count; ++i)
            acc += (unsigned)a[i] + (unsigned)b[i] + (unsigned)ci[i];
    uint64_t elapsed = now_ns() - start;
    sink += acc;
    return (double)elapsed / reps;
}
static double bench_bitslice(const uint64_t *a, const uint64_t *b,
                             const uint64_t *ci, size_t batches, unsigned reps) {
    uint64_t acc = 0, start = now_ns();
    for (unsigned r = 0; r < reps; ++r)
        for (size_t i = 0; i < batches; ++i) {
            uint64_t s[WIDTH], co;
            add8_bitslice(&a[i * WIDTH], &b[i * WIDTH], ci[i], s, &co);
            acc += checksum_bitslice(s, co);
        }
    uint64_t elapsed = now_ns() - start;
    sink += acc;
    return (double)elapsed / reps;
}
static int benchmark(void) {
    const size_t batches = 4096;
    const unsigned reps = 7;
    uint64_t *a = malloc(batches * WIDTH * sizeof(*a));
    uint64_t *b = malloc(batches * WIDTH * sizeof(*b));
    uint64_t *ci = malloc(batches * sizeof(*ci));
    size_t count = batches * LANES;
    uint8_t *scalar_a = malloc(count), *scalar_b = malloc(count), *scalar_ci = malloc(count);
    if (!a || !b || !ci || !scalar_a || !scalar_b || !scalar_ci) {
        free(a); free(b); free(ci); free(scalar_a); free(scalar_b); free(scalar_ci); return 1;
    }
    uint64_t seed = UINT64_C(0x123456789abcdef);
    for (size_t i = 0; i < batches; ++i) {
        ci[i] = rng_next(&seed);
        for (unsigned bit = 0; bit < WIDTH; ++bit) {
            a[i * WIDTH + bit] = rng_next(&seed);
            b[i * WIDTH + bit] = rng_next(&seed);
        }
    }
    /* Unpack scalar inputs outside timing; scalar baseline uses native uint8_t values. */
    for (size_t i = 0; i < batches; ++i)
        for (unsigned lane = 0; lane < LANES; ++lane) {
            unsigned av = 0, bv = 0;
            for (unsigned bit = 0; bit < WIDTH; ++bit) {
                av |= (unsigned)((a[i * WIDTH + bit] >> lane) & 1u) << bit;
                bv |= (unsigned)((b[i * WIDTH + bit] >> lane) & 1u) << bit;
            }
            size_t k = i * LANES + lane;
            scalar_a[k] = (uint8_t)av;
            scalar_b[k] = (uint8_t)bv;
            scalar_ci[k] = (uint8_t)((ci[i] >> lane) & 1u);
        }
    /* Equal logical checksum is verified outside the timed region. */
    uint64_t scalar_check = 0, bitslice_check = 0;
    for (size_t i = 0; i < batches; ++i) {
        uint64_t s[WIDTH], co;
        add8_bitslice(&a[i * WIDTH], &b[i * WIDTH], ci[i], s, &co);
        bitslice_check += checksum_bitslice(s, co);
        for (unsigned lane = 0; lane < LANES; ++lane) {
            unsigned av = 0, bv = 0;
            for (unsigned bit = 0; bit < WIDTH; ++bit) {
                av |= (unsigned)((a[i * WIDTH + bit] >> lane) & 1u) << bit;
                bv |= (unsigned)((b[i * WIDTH + bit] >> lane) & 1u) << bit;
            }
            scalar_check += (unsigned)scalar_a[i * LANES + lane] +
                            (unsigned)scalar_b[i * LANES + lane] +
                            (unsigned)scalar_ci[i * LANES + lane];
        }
    }
    if (scalar_check != bitslice_check) {
        fprintf(stderr, "benchmark checksum mismatch: %" PRIu64 " != %" PRIu64 "\n",
                scalar_check, bitslice_check);
        free(a); free(b); free(ci); free(scalar_a); free(scalar_b); free(scalar_ci); return 2;
    }
    double scalar = bench_scalar(scalar_a, scalar_b, scalar_ci, count, reps);
    double bitslice = bench_bitslice(a, b, ci, batches, reps);
    printf("BENCH 8-bit-add batches=%zu lanes=%zu scalar_ns=%.0f bitslice_ns=%.0f speedup=%.3fx checksum=%" PRIu64 "\n",
           batches, batches * (size_t)LANES, scalar, bitslice, scalar / bitslice, scalar_check);
    free(a); free(b); free(ci); free(scalar_a); free(scalar_b); free(scalar_ci);
    return 0;
}
int main(void) {
    if (exhaustive_test() || randomized_test() || benchmark()) return 1;
    printf("ALL MULTI-STAGE BIT-SLICE TESTS PASSED sink=%" PRIu64 "\n", sink);
    return 0;
}
