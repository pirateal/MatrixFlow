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
static uint64_t aarch64_block(uint64_t a, uint64_t b) {
    register uint64_t x0 __asm__("x0") = a;
    register uint64_t x1 __asm__("x1") = b;
    register uint64_t x2 __asm__("x2");
    __asm__ volatile(
        "add x0, x0, #17\n"
        "eor x1, x0, x1\n"
        "lsl x2, x1, #13\n"
        "asr x2, x2, #1\n"
        : "+r"(x0), "+r"(x1), "=r"(x2)
        :
        : "cc");
    return x2;
}

int main(void) {
    uint64_t seed = UINT64_C(0x4d465f4755455354);
    uint64_t hash = UINT64_C(1469598103934665603);
    for (unsigned lane = 0; lane < 64; ++lane) {
        uint64_t a = next_value(&seed);
        uint64_t b = next_value(&seed);
        uint64_t out = aarch64_block(a, b);
        hash ^= out;
        hash *= UINT64_C(1099511628211);
    }
    printf("MATRIXFLOW_AARCH64_ASM_PASS lanes=64 hash=%016" PRIx64 "\n", hash);
    return 0;
}
