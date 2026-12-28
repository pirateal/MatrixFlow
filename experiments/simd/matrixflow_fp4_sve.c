#include "matrixflow_fp4_kernels.h"
#include <arm_sve.h>
#include <stddef.h>
#include <stdint.h>

#if !defined(__aarch64__) || !defined(__linux__)
#error "This SVE translation unit is intended for Linux/AArch64 builds."
#endif

static uint8_t base16_scalar_tail(uint8_t a, uint8_t b) {
    unsigned lo = (unsigned)(a & 15u) + (unsigned)(b & 15u);
    unsigned hi = (unsigned)(a >> 4) + (unsigned)(b >> 4) + (lo >> 4);
    return (uint8_t)(((hi & 15u) << 4) | (lo & 15u));
}

void mf_fp4_add_sve(const uint8_t *a, const uint8_t *b, uint8_t *out, size_t n) {
    const svbool_t pg = svptrue_b8();
    const size_t vl = svcntb();
    size_t i = 0;
    const svuint8_t mask = svdup_n_u8(0x0f);
    const svuint8_t one = svdup_n_u8(0x01);
    while (i + vl <= n) {
        const svuint8_t va = svld1_u8(pg, a + i);
        const svuint8_t vb = svld1_u8(pg, b + i);
        const svuint8_t lo = svadd_u8_x(pg, svand_n_u8_x(pg, va, 0x0f),
                                            svand_n_u8_x(pg, vb, 0x0f));
        const svuint8_t carry = svand_u8_x(pg, svlsr_n_u8_x(pg, lo, 4), one);
        const svuint8_t hi = svadd_u8_x(pg,
            svadd_u8_x(pg, svlsr_n_u8_x(pg, va, 4), svlsr_n_u8_x(pg, vb, 4)),
            carry);
        const svuint8_t high = svlsl_n_u8_x(pg, svand_u8_x(pg, hi, mask), 4);
        const svuint8_t result = svorr_u8_x(pg, high, svand_u8_x(pg, lo, mask));
        svst1_u8(pg, out + i, result);
        i += vl;
    }
    for (; i < n; ++i) out[i] = base16_scalar_tail(a[i], b[i]);
}

void mf_fp4_add_lanes_sve(const uint8_t *a, const uint8_t *b,
                          uint8_t *sum, uint8_t *carry_flags, size_t n) {
    const svbool_t pg = svptrue_b8();
    const size_t vl = svcntb();
    size_t i = 0;
    const svuint8_t mask = svdup_n_u8(0x0f);
    const svuint8_t one = svdup_n_u8(0x01);
    while (i + vl <= n) {
        const svuint8_t va = svld1_u8(pg, a + i);
        const svuint8_t vb = svld1_u8(pg, b + i);
        const svuint8_t lo = svadd_u8_x(pg,
            svand_u8_x(pg, va, mask), svand_u8_x(pg, vb, mask));
        const svuint8_t hi = svadd_u8_x(pg,
            svlsr_n_u8_x(pg, va, 4), svlsr_n_u8_x(pg, vb, 4));
        const svuint8_t low_sum = svand_u8_x(pg, lo, mask);
        const svuint8_t high_sum = svlsl_n_u8_x(pg, svand_u8_x(pg, hi, mask), 4);
        const svuint8_t low_carry = svand_u8_x(pg, svlsr_n_u8_x(pg, lo, 4), one);
        const svuint8_t high_carry = svlsl_n_u8_x(
            pg, svand_u8_x(pg, svlsr_n_u8_x(pg, hi, 4), one), 1);
        const svuint8_t result = svorr_u8_x(pg, low_sum, high_sum);
        const svuint8_t flags = svorr_u8_x(pg, low_carry, high_carry);
        svst1_u8(pg, sum + i, result);
        svst1_u8(pg, carry_flags + i, flags);
        i += vl;
    }
    for (; i < n; ++i) {
        unsigned lo = (unsigned)(a[i] & 15u) + (unsigned)(b[i] & 15u);
        unsigned hi = (unsigned)(a[i] >> 4) + (unsigned)(b[i] >> 4);
        sum[i] = (uint8_t)(((hi & 15u) << 4) | (lo & 15u));
        carry_flags[i] = (uint8_t)((lo >> 4) | ((hi >> 4) << 1));
    }
}
