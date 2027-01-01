#include "matrixflow_fp4_fused_alu.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int matrixflow_fp4_fused_alu_gate_reference(
    const uint8_t *, const uint8_t *, const uint8_t *, uint8_t *, size_t);

static uint8_t reference(uint8_t a, uint8_t b, uint8_t op) {
    a &= 15u;
    b &= 15u;
    switch (op & 3u) {
        case 0u: return (uint8_t)((a + b) & 15u);
        case 1u: return (uint8_t)(a ^ b);
        case 2u: return (uint8_t)(a & b);
        default: return (uint8_t)(a | b);
    }
}

static uint32_t next_random(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *state = x;
    return x;
}

int main(void) {
    uint8_t a[65536], b[65536], op[65536], fast[65536], gate[65536];
    size_t n = 0u;

    /* Exhaust all 16 x 16 x 4 possible ALU input combinations. */
    for (unsigned av = 0; av < 16u; ++av) {
        for (unsigned bv = 0; bv < 16u; ++bv) {
            for (unsigned code = 0; code < 4u; ++code) {
                a[n] = (uint8_t)av;
                b[n] = (uint8_t)bv;
                op[n] = (uint8_t)code;
                ++n;
            }
        }
    }
    if (matrixflow_fp4_fused_alu_u8(a, b, op, fast, n) != 0 ||
        matrixflow_fp4_fused_alu_gate_reference(a, b, op, gate, n) != 0) {
        return 1;
    }
    for (size_t i = 0; i < n; ++i) {
        if (fast[i] != reference(a[i], b[i], op[i]) || gate[i] != fast[i]) {
            fprintf(stderr, "exhaustive mismatch at %zu\n", i);
            return 2;
        }
    }
    printf("EXHAUSTIVE_PASS combinations=%zu\n", n);

    /* Check high input bits are masked and test a larger deterministic batch. */
    uint32_t rng = UINT32_C(0x4D46504E);
    for (size_t i = 0; i < 65536u; ++i) {
        a[i] = (uint8_t)next_random(&rng);
        b[i] = (uint8_t)next_random(&rng);
        op[i] = (uint8_t)next_random(&rng);
    }
    if (matrixflow_fp4_fused_alu_u8(a, b, op, fast, 65536u) != 0 ||
        matrixflow_fp4_fused_alu_gate_reference(a, b, op, gate, 65536u) != 0) {
        return 3;
    }
    for (size_t i = 0; i < 65536u; ++i) {
        if (fast[i] != reference(a[i], b[i], op[i]) || gate[i] != fast[i]) {
            fprintf(stderr, "random mismatch at %zu\n", i);
            return 4;
        }
    }
    printf("RANDOM_PASS elements=65536\n");

    if (matrixflow_fp4_fused_alu_u8(0, 0, 0, 0, 1u) != -1 ||
        matrixflow_fp4_fused_alu_u8(0, 0, 0, 0, 0u) != 0) {
        fprintf(stderr, "ABI argument validation failed\n");
        return 5;
    }
    printf("ABI_PASS null_and_empty_cases=2\n");
    return 0;
}
