#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <inttypes.h>
#include <time.h>

#define LANES 64u
#define WIDTH 8u
#define OP_ADD 0u
#define OP_XOR 1u
#define OP_AND 2u
#define OP_OR  3u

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

/* A bit plane contains one Boolean value from each independent lane. */
static void alu8_bitslice(const uint64_t a[WIDTH], const uint64_t b[WIDTH],
                          uint64_t op0, uint64_t op1,
                          uint64_t out[WIDTH], uint64_t *carry_out) {
    uint64_t add[WIDTH], x[WIDTH], n[WIDTH], o[WIDTH], c = 0;
    for (unsigned bit = 0; bit < WIDTH; ++bit) {
        uint64_t p = a[bit] ^ b[bit];
        add[bit] = p ^ c;
        c = (a[bit] & b[bit]) | (p & c);
        x[bit] = p;
        n[bit] = a[bit] & b[bit];
        o[bit] = a[bit] | b[bit];
    }
    *carry_out = c & ~(op0 | op1); /* carry is meaningful only for ADD */
    for (unsigned bit = 0; bit < WIDTH; ++bit) {
        uint64_t m_add = ~(op0 | op1);
        uint64_t m_xor = op0 & ~op1;
        uint64_t m_and = ~op0 & op1;
        uint64_t m_or  = op0 & op1;
        out[bit] = (add[bit] & m_add) | (x[bit] & m_xor) |
                   (n[bit] & m_and) | (o[bit] & m_or);
    }
}
static unsigned scalar_alu(uint8_t a, uint8_t b, unsigned op, unsigned *carry) {
    unsigned result;
    *carry = 0;
    switch (op) {
        case OP_ADD: result = (unsigned)a + (unsigned)b; *carry = result >> 8; break;
        case OP_XOR: result = (unsigned)(a ^ b); break;
        case OP_AND: result = (unsigned)(a & b); break;
        default: result = (unsigned)(a | b); break;
    }
    return result & 255u;
}
static unsigned unpack8(const uint64_t p[WIDTH], unsigned lane) {
    unsigned value = 0;
    for (unsigned bit = 0; bit < WIDTH; ++bit)
        value |= (unsigned)((p[bit] >> lane) & 1u) << bit;
    return value;
}
static void pack8(uint64_t p[WIDTH], unsigned lane, unsigned value) {
    for (unsigned bit = 0; bit < WIDTH; ++bit)
        if ((value >> bit) & 1u) p[bit] |= UINT64_C(1) << lane;
}
static int exhaustive_test(void) {
    for (unsigned op = 0; op < 4; ++op) {
        for (unsigned av = 0; av < 256; ++av) {
            for (unsigned bv = 0; bv < 256; ++bv) {
                uint64_t a[WIDTH] = {0}, b[WIDTH] = {0};
                uint64_t out[WIDTH], carry, op0 = 0, op1 = 0;
                for (unsigned lane = 0; lane < LANES; ++lane) {
                    pack8(a, lane, av); pack8(b, lane, bv);
                    if (op & 1u) op0 |= UINT64_C(1) << lane;
                    if (op & 2u) op1 |= UINT64_C(1) << lane;
                }
                alu8_bitslice(a, b, op0, op1, out, &carry);
                unsigned expected_carry = 0;
                unsigned expected = scalar_alu((uint8_t)av, (uint8_t)bv, op, &expected_carry);
                for (unsigned lane = 0; lane < LANES; ++lane) {
                    if (unpack8(out, lane) != expected ||
                        (unsigned)((carry >> lane) & 1u) != expected_carry) {
                        fprintf(stderr, "ALU exhaustive mismatch op=%u a=%u b=%u lane=%u\n",
                                op, av, bv, lane);
                        return 1;
                    }
                }
            }
        }
    }
    puts("PASS exhaustive ALU: 4 operations x 256 x 256 operand pairs");
    return 0;
}
static int randomized_test(void) {
    uint64_t seed = UINT64_C(0x6a09e667f3bcc909);
    for (unsigned batch = 0; batch < 10000; ++batch) {
        uint64_t a[WIDTH], b[WIDTH], out[WIDTH], carry;
        uint64_t op0 = rng_next(&seed), op1 = rng_next(&seed);
        for (unsigned bit = 0; bit < WIDTH; ++bit) {
            a[bit] = rng_next(&seed); b[bit] = rng_next(&seed);
        }
        alu8_bitslice(a, b, op0, op1, out, &carry);
        for (unsigned lane = 0; lane < LANES; ++lane) {
            unsigned op = (unsigned)((op0 >> lane) & 1u) |
                          ((unsigned)((op1 >> lane) & 1u) << 1);
            unsigned c, expected = scalar_alu((uint8_t)unpack8(a, lane),
                                               (uint8_t)unpack8(b, lane), op, &c);
            if (unpack8(out, lane) != expected ||
                (unsigned)((carry >> lane) & 1u) != c) return 2;
        }
    }
    puts("PASS 640,000 randomized mixed-operation lane cases");
    return 0;
}
static uint64_t checksum_planes(const uint64_t out[WIDTH], uint64_t carry) {
    uint64_t total = (uint64_t)popcount64(carry) << 8;
    for (unsigned bit = 0; bit < WIDTH; ++bit)
        total += (uint64_t)popcount64(out[bit]) << bit;
    return total;
}
static double bench_scalar(const uint8_t *a, const uint8_t *b, const uint8_t *op,
                           size_t count, unsigned reps) {
    uint64_t acc = 0, start = now_ns();
    for (unsigned r = 0; r < reps; ++r)
        for (size_t i = 0; i < count; ++i) {
            unsigned c;
            acc += scalar_alu(a[i], b[i], op[i], &c) + (c << 8);
        }
    uint64_t elapsed = now_ns() - start;
    sink += acc;
    return (double)elapsed / reps;
}
static double bench_bitslice(const uint64_t *a, const uint64_t *b,
                             const uint64_t *op0, const uint64_t *op1,
                             size_t batches, unsigned reps) {
    uint64_t acc = 0, start = now_ns();
    for (unsigned r = 0; r < reps; ++r)
        for (size_t i = 0; i < batches; ++i) {
            uint64_t out[WIDTH], carry;
            alu8_bitslice(&a[i * WIDTH], &b[i * WIDTH], op0[i], op1[i], out, &carry);
            acc += checksum_planes(out, carry);
        }
    uint64_t elapsed = now_ns() - start;
    sink += acc;
    return (double)elapsed / reps;
}
static int benchmark(void) {
    const size_t batches = 4096, count = batches * LANES;
    const unsigned reps = 9;
    uint64_t *a = malloc(batches * WIDTH * sizeof(*a));
    uint64_t *b = malloc(batches * WIDTH * sizeof(*b));
    uint64_t *op0 = malloc(batches * sizeof(*op0)), *op1 = malloc(batches * sizeof(*op1));
    uint8_t *sa = malloc(count), *sb = malloc(count), *so = malloc(count);
    if (!a || !b || !op0 || !op1 || !sa || !sb || !so) {
        free(a); free(b); free(op0); free(op1); free(sa); free(sb); free(so); return 1;
    }
    uint64_t seed = UINT64_C(0xbb67ae8584caa73b);
    for (size_t i = 0; i < batches; ++i) {
        op0[i] = rng_next(&seed); op1[i] = rng_next(&seed);
        for (unsigned bit = 0; bit < WIDTH; ++bit) {
            a[i * WIDTH + bit] = rng_next(&seed);
            b[i * WIDTH + bit] = rng_next(&seed);
        }
        for (unsigned lane = 0; lane < LANES; ++lane) {
            size_t k = i * LANES + lane;
            sa[k] = (uint8_t)unpack8(&a[i * WIDTH], lane);
            sb[k] = (uint8_t)unpack8(&b[i * WIDTH], lane);
            so[k] = (uint8_t)(((op0[i] >> lane) & 1u) | (((op1[i] >> lane) & 1u) << 1));
        }
    }
    uint64_t scalar_check = 0, bitslice_check = 0;
    for (size_t i = 0; i < batches; ++i) {
        uint64_t out[WIDTH], carry;
        alu8_bitslice(&a[i * WIDTH], &b[i * WIDTH], op0[i], op1[i], out, &carry);
        bitslice_check += checksum_planes(out, carry);
    }
    for (size_t i = 0; i < count; ++i) {
        unsigned c;
        scalar_check += scalar_alu(sa[i], sb[i], so[i], &c) + (c << 8);
    }
    if (scalar_check != bitslice_check) {
        fprintf(stderr, "ALU benchmark checksum mismatch: %" PRIu64 " != %" PRIu64 "\n",
                scalar_check, bitslice_check);
        free(a); free(b); free(op0); free(op1); free(sa); free(sb); free(so); return 2;
    }
    double scalar = bench_scalar(sa, sb, so, count, reps);
    double bitslice = bench_bitslice(a, b, op0, op1, batches, reps);
    printf("BENCH mixed-ALU lanes=%zu scalar_ns=%.0f bitslice_ns=%.0f speedup=%.3fx checksum=%" PRIu64 "\n",
           count, scalar, bitslice, scalar / bitslice, scalar_check);
    free(a); free(b); free(op0); free(op1); free(sa); free(sb); free(so);
    return 0;
}
int main(void) {
    if (exhaustive_test() || randomized_test() || benchmark()) return 1;
    printf("ALL BIT-SLICED ALU TESTS PASSED sink=%" PRIu64 "\n", sink);
    return 0;
}
