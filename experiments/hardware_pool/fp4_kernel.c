#include <stddef.h>
#include <stdint.h>

/* Truth-table encoding matches MatrixFlow's existing FP4 LUT2 fabric. */
static inline uint64_t mf_lut2(uint64_t a, uint64_t b, uint8_t truth) {
    uint64_t r = 0;
    if (truth & 1u) r |= ~a & ~b;
    if (truth & 2u) r |= ~a & b;
    if (truth & 4u) r |= a & ~b;
    if (truth & 8u) r |= a & b;
    return r;
}

/*
 * Process 64 independent four-bit additions per pass.
 * Each bit of each uint64_t plane is one FP4 lane.
 * The final carry is intentionally discarded: arithmetic is modulo 16.
 *
 * This is portable C11 and builds as a shared library on x86-64 and ARM64.
 */
int matrixflow_fp4_add_mod16(const uint8_t *a,
                             const uint8_t *b,
                             uint8_t *out,
                             size_t count) {
    if ((count != 0u) && (!a || !b || !out)) return -1;

    for (size_t base = 0; base < count; base += 64u) {
        const size_t lanes = (count - base < 64u) ? count - base : 64u;
        uint64_t ap[4] = {0, 0, 0, 0};
        uint64_t bp[4] = {0, 0, 0, 0};
        uint64_t sums[4] = {0, 0, 0, 0};
        uint64_t carry = 0;

        for (size_t lane = 0; lane < lanes; ++lane) {
            const uint64_t mask = UINT64_C(1) << lane;
            const uint8_t av = a[base + lane];
            const uint8_t bv = b[base + lane];
            if (av > 15u || bv > 15u) return -2;
            for (unsigned bit = 0; bit < 4u; ++bit) {
                if ((av >> bit) & 1u) ap[bit] |= mask;
                if ((bv >> bit) & 1u) bp[bit] |= mask;
            }
        }

        for (unsigned bit = 0; bit < 4u; ++bit) {
            const uint64_t propagate = mf_lut2(ap[bit], bp[bit], 0x6u);
            const uint64_t generate = mf_lut2(ap[bit], bp[bit], 0x8u);
            const uint64_t propagate_carry = mf_lut2(propagate, carry, 0x8u);
            sums[bit] = mf_lut2(propagate, carry, 0x6u);
            carry = mf_lut2(generate, propagate_carry, 0xEu);
        }

        for (size_t lane = 0; lane < lanes; ++lane) {
            const uint64_t mask = UINT64_C(1) << lane;
            uint8_t value = 0;
            for (unsigned bit = 0; bit < 4u; ++bit) {
                value |= (uint8_t)(((sums[bit] & mask) != 0u) << bit);
            }
            out[base + lane] = value;
        }
    }
    return 0;
}
