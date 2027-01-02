#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

static uint64_t next_value(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *state = x;
    return x * UINT64_C(2685821657736338717);
}

__attribute__((noinline))
static void aarch64_hot_prefix(uint64_t a, uint64_t b, uint64_t c,
                               uint64_t out[4]) {
    register uint64_t x0 __asm__("x0") = a;
    register uint64_t x1 __asm__("x1") = b;
    register uint64_t x2 __asm__("x2") = c;
    register uint64_t x3 __asm__("x3");
    register uint64_t x6 __asm__("x6");
    __asm__ volatile(
        "eor x0, x0, x0, lsl #12\n"
        "eor x0, x0, x0, lsr #7\n"
        "and x6, x0, #0xff\n"
        "and w1, w0, #0xff\n"
        "add w1, w1, #0x11\n"
        "eor x0, x0, x0, lsl #17\n"
        "eor x3, x0, x2\n"
        "and x1, x1, #0xff\n"
        : "+r"(x0), "+r"(x1), "=r"(x3), "=r"(x6)
        : "r"(x2)
        : "cc");
    out[0] = x0; out[1] = x1; out[2] = x3; out[3] = x6;
}

int main(void) {
    uint64_t seed = UINT64_C(0x4d465f4755455354);
    uint64_t hash = UINT64_C(1469598103934665603);
    for (unsigned lane = 0; lane < 64; ++lane) {
        uint64_t out[4];
        uint64_t a = next_value(&seed);
        uint64_t b = next_value(&seed);
        uint64_t c = next_value(&seed);
        aarch64_hot_prefix(a, b, c, out);
        for (unsigned i = 0; i < 4; ++i) {
            hash ^= out[i];
            hash *= UINT64_C(1099511628211);
        }
    }
    printf("MATRIXFLOW_AARCH64_ASM_FALLBACK_PASS lanes=64 hash=%016" PRIx64 "\n", hash);
    return 0;
}
