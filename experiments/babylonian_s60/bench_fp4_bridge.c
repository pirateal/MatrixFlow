#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LANES 64u
#define SAMPLES 7u

typedef struct { uint64_t p[6]; } Planes;

static double now_s(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static uint32_t rng_state = UINT32_C(0x60f04a11);
static uint32_t rng32(void) {
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng_state = x;
    return x;
}

static void transpose_in(const uint8_t *src, Planes *out) {
    memset(out, 0, sizeof(*out));
    for (unsigned lane = 0; lane < LANES; ++lane) {
        uint64_t mask = UINT64_C(1) << lane;
        for (unsigned bit = 0; bit < 6; ++bit)
            if ((src[lane] >> bit) & 1u) out->p[bit] |= mask;
    }
}

static void transpose_out(const Planes *src, uint8_t *out) {
    for (unsigned lane = 0; lane < LANES; ++lane) {
        uint8_t value = 0;
        for (unsigned bit = 0; bit < 6; ++bit)
            value |= (uint8_t)(((src->p[bit] >> lane) & 1u) << bit);
        out[lane] = value;
    }
}

static void add_const_7(const uint64_t in[7], unsigned constant, uint64_t out[7]) {
    uint64_t carry = 0;
    for (unsigned bit = 0; bit < 7; ++bit) {
        uint64_t b = ((constant >> bit) & 1u) ? UINT64_MAX : 0;
        uint64_t a = in[bit];
        out[bit] = a ^ b ^ carry;
        carry = (a & b) | (a & carry) | (b & carry);
    }
}

static void add64(const Planes *a, const Planes *b, uint64_t carry_in,
                  Planes *out, uint64_t *carry_out) {
    uint64_t raw[7], corrected[7], carry = carry_in;
    for (unsigned bit = 0; bit < 6; ++bit) {
        uint64_t propagate = a->p[bit] ^ b->p[bit];
        raw[bit] = propagate ^ carry;
        carry = (a->p[bit] & b->p[bit]) | (propagate & carry);
    }
    raw[6] = carry;
    uint64_t overflow = raw[6] | (raw[5] & raw[4] & (raw[3] | raw[2]));
    add_const_7(raw, 68u, corrected);
    for (unsigned bit = 0; bit < 6; ++bit)
        out->p[bit] = (raw[bit] & ~overflow) | (corrected[bit] & overflow);
    *carry_out = overflow;
}

static uint64_t checksum(const uint8_t *p, size_t n) {
    uint64_t h = UINT64_C(1469598103934665603);
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= UINT64_C(1099511628211); }
    return h;
}

static double median(double *v) {
    for (unsigned i = 0; i < SAMPLES; ++i)
        for (unsigned j = i + 1; j < SAMPLES; ++j)
            if (v[j] < v[i]) { double t = v[i]; v[i] = v[j]; v[j] = t; }
    return v[SAMPLES / 2u];
}

static int run_size(size_t n) {
    n = (n + LANES - 1u) & ~(size_t)(LANES - 1u);
    uint8_t *a = malloc(n), *b = malloc(n), *ci = malloc(n);
    uint8_t *scalar = malloc(n), *bitplane = malloc(n);
    uint8_t *scalar_c = malloc(n), *plane_c = malloc(n);
    if (!a || !b || !ci || !scalar || !bitplane || !scalar_c || !plane_c) return 0;
    for (size_t i = 0; i < n; ++i) {
        a[i] = (uint8_t)(rng32() % 60u);
        b[i] = (uint8_t)(rng32() % 60u);
        ci[i] = (uint8_t)(rng32() & 1u);
    }
    for (size_t i = 0; i < n; ++i) {
        unsigned total = (unsigned)a[i] + b[i] + ci[i];
        scalar[i] = (uint8_t)(total % 60u);
        scalar_c[i] = (uint8_t)(total / 60u);
    }
    for (size_t base = 0; base < n; base += LANES) {
        Planes pa, pb, po;
        transpose_in(a + base, &pa); transpose_in(b + base, &pb);
        uint64_t carry_mask = 0, carry_out;
        for (unsigned lane = 0; lane < LANES; ++lane)
            carry_mask |= (uint64_t)ci[base + lane] << lane;
        add64(&pa, &pb, carry_mask, &po, &carry_out);
        transpose_out(&po, bitplane + base);
        for (unsigned lane = 0; lane < LANES; ++lane)
            plane_c[base + lane] = (uint8_t)((carry_out >> lane) & 1u);
    }
    if (memcmp(scalar, bitplane, n) || memcmp(scalar_c, plane_c, n)) {
        fprintf(stderr, "correctness failure at n=%zu\n", n);
        return 0;
    }

    double scalar_times[SAMPLES], plane_times[SAMPLES];
    volatile uint64_t sink = 0;
    for (unsigned s = 0; s < SAMPLES; ++s) {
        double t = now_s();
        for (size_t i = 0; i < n; ++i) {
            unsigned total = (unsigned)a[i] + b[i] + ci[i];
            scalar[i] = (uint8_t)(total % 60u);
            scalar_c[i] = (uint8_t)(total / 60u);
        }
        scalar_times[s] = now_s() - t;
        sink ^= checksum(scalar, n) ^ checksum(scalar_c, n);

        t = now_s();
        for (size_t base = 0; base < n; base += LANES) {
            Planes pa, pb, po;
            transpose_in(a + base, &pa); transpose_in(b + base, &pb);
            uint64_t carry_mask = 0, carry_out;
            for (unsigned lane = 0; lane < LANES; ++lane)
                carry_mask |= (uint64_t)ci[base + lane] << lane;
            add64(&pa, &pb, carry_mask, &po, &carry_out);
            transpose_out(&po, bitplane + base);
            for (unsigned lane = 0; lane < LANES; ++lane)
                plane_c[base + lane] = (uint8_t)((carry_out >> lane) & 1u);
        }
        plane_times[s] = now_s() - t;
        sink ^= checksum(bitplane, n) ^ checksum(plane_c, n);
    }
    double sm = median(scalar_times), pm = median(plane_times);
    printf("{\"record\":\"comparison\",\"digits\":%zu,"
           "\"bytes_per_input\":%zu,\"scalar_ns_per_digit\":%.4f,"
           "\"bitplane_ns_per_digit\":%.4f,\"scalar_over_bitplane\":%.5f,"
           "\"correctness\":\"passed\",\"sink\":%" PRIu64 "}\n",
           n, n, sm * 1e9 / n, pm * 1e9 / n, sm / pm, sink);
    free(a); free(b); free(ci); free(scalar); free(bitplane);
    free(scalar_c); free(plane_c);
    return 1;
}

int main(void) {
    const size_t sizes[] = {4096u, 32768u, 262144u, 2097152u, 8388608u};
    printf("{\"record\":\"benchmark\",\"name\":\"S60 six-plane bridge\","
           "\"lanes_per_word\":64,\"samples\":%u}\n", SAMPLES);
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i)
        if (!run_size(sizes[i])) return 2;
    printf("{\"record\":\"completion\",\"status\":\"passed\"}\n");
    return 0;
}
