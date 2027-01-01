#include "matrixflow_fp4_fused_alu.h"

#include <stdint.h>

static inline uint8_t mf4_lut2(uint8_t a, uint8_t b, uint8_t truth) {
    const unsigned index = ((unsigned)(a & 1u) << 1u) | (unsigned)(b & 1u);
    return (uint8_t)((truth >> index) & 1u);
}

static inline uint8_t mf4_add_gate(uint8_t a, uint8_t b) {
    uint8_t carry = 0u;
    uint8_t result = 0u;
    for (unsigned bit = 0; bit < 4u; ++bit) {
        const uint8_t av = (uint8_t)((a >> bit) & 1u);
        const uint8_t bv = (uint8_t)((b >> bit) & 1u);
        const uint8_t propagate = mf4_lut2(av, bv, 0x6u);
        const uint8_t generate = mf4_lut2(av, bv, 0x8u);
        const uint8_t sum = mf4_lut2(propagate, carry, 0x6u);
        const uint8_t carry_propagate = mf4_lut2(propagate, carry, 0x8u);
        carry = mf4_lut2(generate, carry_propagate, 0xEu);
        result = (uint8_t)(result | (uint8_t)(sum << bit));
    }
    return result;
}

/* One fused operation per element. The switch represents the operation
 * selection inside the custom op, avoiding host-side dispatch per gate. */
int matrixflow_fp4_fused_alu_u8(
    const uint8_t *a,
    const uint8_t *b,
    const uint8_t *op,
    uint8_t *y,
    size_t count) {
    if (count != 0u && (a == 0 || b == 0 || op == 0 || y == 0)) {
        return -1;
    }
    for (size_t i = 0; i < count; ++i) {
        const uint8_t av = (uint8_t)(a[i] & 0x0Fu);
        const uint8_t bv = (uint8_t)(b[i] & 0x0Fu);
        switch (op[i] & 0x03u) {
            case 0u: y[i] = (uint8_t)((av + bv) & 0x0Fu); break;
            case 1u: y[i] = (uint8_t)(av ^ bv); break;
            case 2u: y[i] = (uint8_t)(av & bv); break;
            case 3u: y[i] = (uint8_t)(av | bv); break;
            default: return -2;
        }
    }
    return 0;
}

/* Reference variant using MatrixFlow's LUT2-defined ripple-carry adder.
 * Exposed for correctness comparison and future custom-op kernel work. */
int matrixflow_fp4_fused_alu_gate_reference(
    const uint8_t *a,
    const uint8_t *b,
    const uint8_t *op,
    uint8_t *y,
    size_t count) {
    if (count != 0u && (a == 0 || b == 0 || op == 0 || y == 0)) {
        return -1;
    }
    for (size_t i = 0; i < count; ++i) {
        const uint8_t av = (uint8_t)(a[i] & 0x0Fu);
        const uint8_t bv = (uint8_t)(b[i] & 0x0Fu);
        switch (op[i] & 0x03u) {
            case 0u: y[i] = mf4_add_gate(av, bv); break;
            case 1u: y[i] = (uint8_t)(av ^ bv); break;
            case 2u: y[i] = (uint8_t)(av & bv); break;
            case 3u: y[i] = (uint8_t)(av | bv); break;
            default: return -2;
        }
    }
    return 0;
}
