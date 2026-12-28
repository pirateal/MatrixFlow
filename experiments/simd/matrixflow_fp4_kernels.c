#include "matrixflow_fp4_kernels.h"
#include "matrixflow_cpu_features.h"
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
#define MF_TARGET_AVX2 __attribute__((target("avx2")))
#define MF_TARGET_AVX512 __attribute__((target("avx512f,avx512bw")))
#else
#define MF_TARGET_AVX2
#define MF_TARGET_AVX512
#endif
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__linux__) && defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
extern void mf_fp4_add_sve(const uint8_t *, const uint8_t *, uint8_t *, size_t) __attribute__((weak));
extern void mf_fp4_add_lanes_sve(const uint8_t *, const uint8_t *, uint8_t *, uint8_t *, size_t) __attribute__((weak));
#endif

#if defined(__clang__)
#define MF_NOVECTOR __attribute__((optnone))
#elif defined(__GNUC__)
#define MF_NOVECTOR __attribute__((optimize("no-tree-vectorize")))
#else
#define MF_NOVECTOR
#endif

static uint8_t add_packed_byte(uint8_t a, uint8_t b) {
    unsigned lo = (unsigned)(a & 15u) + (unsigned)(b & 15u);
    unsigned hi = (unsigned)(a >> 4) + (unsigned)(b >> 4) + (lo >> 4);
    return (uint8_t)(((hi & 15u) << 4) | (lo & 15u));
}
MF_NOVECTOR void mf_fp4_add_scalar(const uint8_t *a, const uint8_t *b, uint8_t *out, size_t n) {
    size_t i;
    for (i = 0; i < n; ++i) out[i] = add_packed_byte(a[i], b[i]);
}
MF_NOVECTOR void mf_fp4_add_lanes_scalar(const uint8_t *a, const uint8_t *b,
                                          uint8_t *sum, uint8_t *carry_flags, size_t n) {
    size_t i;
    for (i = 0; i < n; ++i) {
        unsigned lo = (unsigned)(a[i] & 15u) + (unsigned)(b[i] & 15u);
        unsigned hi = (unsigned)(a[i] >> 4) + (unsigned)(b[i] >> 4);
        sum[i] = (uint8_t)(((hi & 15u) << 4) | (lo & 15u));
        carry_flags[i] = (uint8_t)((lo >> 4) | ((hi >> 4) << 1));
    }
}

#if defined(__x86_64__) || defined(__i386__)
static MF_TARGET_AVX2 void mf_fp4_add_avx2(const uint8_t *a, const uint8_t *b, uint8_t *out, size_t n) {
    size_t i = 0;
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    const __m256i low_bit_mask = _mm256_set1_epi8(0x01);
    const __m256i high_nibble_mask = _mm256_set1_epi8((char)0xf0);
    for (; i + 32 <= n; i += 32) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(b + i));
        __m256i alo = _mm256_and_si256(va, nibble_mask);
        __m256i blo = _mm256_and_si256(vb, nibble_mask);
        __m256i lo = _mm256_add_epi8(alo, blo);
        __m256i carry = _mm256_and_si256(_mm256_srli_epi16(lo, 4), low_bit_mask);
        __m256i ahi = _mm256_and_si256(_mm256_srli_epi16(va, 4), nibble_mask);
        __m256i bhi = _mm256_and_si256(_mm256_srli_epi16(vb, 4), nibble_mask);
        __m256i hi = _mm256_add_epi8(_mm256_add_epi8(ahi, bhi), carry);
        __m256i high = _mm256_and_si256(_mm256_slli_epi16(hi, 4), high_nibble_mask);
        __m256i result = _mm256_or_si256(high, _mm256_and_si256(lo, nibble_mask));
        _mm256_storeu_si256((__m256i *)(void *)(out + i), result);
    }
    mf_fp4_add_scalar(a + i, b + i, out + i, n - i);
}

static MF_TARGET_AVX2 void mf_fp4_add_lanes_avx2(const uint8_t *a, const uint8_t *b,
                                                  uint8_t *sum, uint8_t *carry_flags, size_t n) {
    size_t i = 0;
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    const __m256i one_mask = _mm256_set1_epi8(0x01);
    const __m256i two_mask = _mm256_set1_epi8(0x02);
    const __m256i high_nibble_mask = _mm256_set1_epi8((char)0xf0);
    for (; i + 32 <= n; i += 32) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(b + i));
        __m256i lo = _mm256_add_epi8(_mm256_and_si256(va, nibble_mask),
                                     _mm256_and_si256(vb, nibble_mask));
        __m256i ahi = _mm256_and_si256(_mm256_srli_epi16(va, 4), nibble_mask);
        __m256i bhi = _mm256_and_si256(_mm256_srli_epi16(vb, 4), nibble_mask);
        __m256i hi = _mm256_add_epi8(ahi, bhi);
        __m256i low_sum = _mm256_and_si256(lo, nibble_mask);
        __m256i high_sum = _mm256_and_si256(_mm256_slli_epi16(hi, 4), high_nibble_mask);
        __m256i low_carry = _mm256_and_si256(_mm256_srli_epi16(lo, 4), one_mask);
        __m256i high_carry = _mm256_and_si256(
            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 4), one_mask), 1),
            two_mask);
        _mm256_storeu_si256((__m256i *)(void *)(sum + i), _mm256_or_si256(low_sum, high_sum));
        _mm256_storeu_si256((__m256i *)(void *)(carry_flags + i),
                            _mm256_or_si256(low_carry, high_carry));
    }
    mf_fp4_add_lanes_scalar(a + i, b + i, sum + i, carry_flags + i, n - i);
}

static MF_TARGET_AVX512 void mf_fp4_add_avx512(const uint8_t *a, const uint8_t *b, uint8_t *out, size_t n) {
    size_t i = 0;
    const __m512i nibble_mask = _mm512_set1_epi8(0x0f);
    const __m512i low_bit_mask = _mm512_set1_epi8(0x01);
    const __m512i high_nibble_mask = _mm512_set1_epi8((char)0xf0);
    for (; i + 64 <= n; i += 64) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vb = _mm512_loadu_si512((const void *)(b + i));
        __m512i alo = _mm512_and_si512(va, nibble_mask);
        __m512i blo = _mm512_and_si512(vb, nibble_mask);
        __m512i lo = _mm512_add_epi8(alo, blo);
        __m512i carry = _mm512_and_si512(_mm512_srli_epi16(lo, 4), low_bit_mask);
        __m512i ahi = _mm512_and_si512(_mm512_srli_epi16(va, 4), nibble_mask);
        __m512i bhi = _mm512_and_si512(_mm512_srli_epi16(vb, 4), nibble_mask);
        __m512i hi = _mm512_add_epi8(_mm512_add_epi8(ahi, bhi), carry);
        __m512i high = _mm512_and_si512(_mm512_slli_epi16(hi, 4), high_nibble_mask);
        __m512i result = _mm512_or_si512(high, _mm512_and_si512(lo, nibble_mask));
        _mm512_storeu_si512((void *)(out + i), result);
    }
    mf_fp4_add_scalar(a + i, b + i, out + i, n - i);
}

static MF_TARGET_AVX512 void mf_fp4_add_lanes_avx512(const uint8_t *a, const uint8_t *b,
                                                      uint8_t *sum, uint8_t *carry_flags, size_t n) {
    size_t i = 0;
    const __m512i nibble_mask = _mm512_set1_epi8(0x0f);
    const __m512i one_mask = _mm512_set1_epi8(0x01);
    const __m512i two_mask = _mm512_set1_epi8(0x02);
    const __m512i high_nibble_mask = _mm512_set1_epi8((char)0xf0);
    for (; i + 64 <= n; i += 64) {
        __m512i va = _mm512_loadu_si512((const void *)(a + i));
        __m512i vb = _mm512_loadu_si512((const void *)(b + i));
        __m512i lo = _mm512_add_epi8(_mm512_and_si512(va, nibble_mask),
                                     _mm512_and_si512(vb, nibble_mask));
        __m512i ahi = _mm512_and_si512(_mm512_srli_epi16(va, 4), nibble_mask);
        __m512i bhi = _mm512_and_si512(_mm512_srli_epi16(vb, 4), nibble_mask);
        __m512i hi = _mm512_add_epi8(ahi, bhi);
        __m512i low_sum = _mm512_and_si512(lo, nibble_mask);
        __m512i high_sum = _mm512_and_si512(_mm512_slli_epi16(hi, 4), high_nibble_mask);
        __m512i low_carry = _mm512_and_si512(_mm512_srli_epi16(lo, 4), one_mask);
        __m512i high_carry = _mm512_and_si512(
            _mm512_slli_epi16(_mm512_and_si512(_mm512_srli_epi16(hi, 4), one_mask), 1),
            two_mask);
        _mm512_storeu_si512((void *)(sum + i), _mm512_or_si512(low_sum, high_sum));
        _mm512_storeu_si512((void *)(carry_flags + i),
                            _mm512_or_si512(low_carry, high_carry));
    }
    mf_fp4_add_lanes_scalar(a + i, b + i, sum + i, carry_flags + i, n - i);
}
#endif

#if defined(__aarch64__)
static void mf_fp4_add_neon(const uint8_t *a, const uint8_t *b, uint8_t *out, size_t n) {
    size_t i = 0;
    const uint8x16_t nibble_mask = vdupq_n_u8(0x0f);
    const uint8x16_t low_bit_mask = vdupq_n_u8(0x01);
    for (; i + 16 <= n; i += 16) {
        uint8x16_t va = vld1q_u8(a + i);
        uint8x16_t vb = vld1q_u8(b + i);
        uint8x16_t alo = vandq_u8(va, nibble_mask);
        uint8x16_t blo = vandq_u8(vb, nibble_mask);
        uint8x16_t lo = vaddq_u8(alo, blo);
        uint8x16_t carry = vandq_u8(vshrq_n_u8(lo, 4), low_bit_mask);
        uint8x16_t ahi = vshrq_n_u8(va, 4);
        uint8x16_t bhi = vshrq_n_u8(vb, 4);
        uint8x16_t hi = vaddq_u8(vaddq_u8(ahi, bhi), carry);
        uint8x16_t high = vshlq_n_u8(vandq_u8(hi, nibble_mask), 4);
        uint8x16_t result = vorrq_u8(high, vandq_u8(lo, nibble_mask));
        vst1q_u8(out + i, result);
    }
    mf_fp4_add_scalar(a + i, b + i, out + i, n - i);
}
static void mf_fp4_add_lanes_neon(const uint8_t *a, const uint8_t *b,
                                   uint8_t *sum, uint8_t *carry_flags, size_t n) {
    size_t i = 0;
    const uint8x16_t nibble_mask = vdupq_n_u8(0x0f);
    const uint8x16_t one_mask = vdupq_n_u8(0x01);
    for (; i + 16 <= n; i += 16) {
        uint8x16_t va = vld1q_u8(a + i);
        uint8x16_t vb = vld1q_u8(b + i);
        uint8x16_t lo = vaddq_u8(vandq_u8(va, nibble_mask), vandq_u8(vb, nibble_mask));
        uint8x16_t hi = vaddq_u8(vshrq_n_u8(va, 4), vshrq_n_u8(vb, 4));
        uint8x16_t low_sum = vandq_u8(lo, nibble_mask);
        uint8x16_t high_sum = vshlq_n_u8(vandq_u8(hi, nibble_mask), 4);
        uint8x16_t low_carry = vandq_u8(vshrq_n_u8(lo, 4), one_mask);
        uint8x16_t high_carry = vshlq_n_u8(vandq_u8(vshrq_n_u8(hi, 4), one_mask), 1);
        vst1q_u8(sum + i, vorrq_u8(low_sum, high_sum));
        vst1q_u8(carry_flags + i, vorrq_u8(low_carry, high_carry));
    }
    mf_fp4_add_lanes_scalar(a + i, b + i, sum + i, carry_flags + i, n - i);
}
#endif

size_t mf_fp4_available_backends(mf_fp4_backend *out, size_t capacity) {
    mf_cpu_features features;
    size_t count = 0;
#define MF_ADD_BACKEND(label, base16_function, lane_function) do { \
        if (out != NULL && count < capacity) { \
            out[count].name = (label); \
            out[count].add_base16 = (base16_function); \
            out[count].add_independent_lanes = (lane_function); \
        } \
        ++count; \
    } while (0)
    MF_ADD_BACKEND("scalar", mf_fp4_add_scalar, mf_fp4_add_lanes_scalar);
    mf_detect_cpu_features(&features);
#if defined(__x86_64__) || defined(__i386__)
    if (mf_cpu_usable(&features, MF_CPU_AVX2))
        MF_ADD_BACKEND("avx2", mf_fp4_add_avx2, mf_fp4_add_lanes_avx2);
    if (mf_cpu_usable(&features, MF_CPU_AVX512F) && mf_cpu_usable(&features, MF_CPU_AVX512BW))
        MF_ADD_BACKEND("avx512", mf_fp4_add_avx512, mf_fp4_add_lanes_avx512);
#elif defined(__aarch64__)
    /* Keep both ARM backends available for same-machine A/B benchmarking.
     * SVE is appended last and therefore remains the default when usable.
     */
    if (mf_cpu_usable(&features, MF_CPU_NEON))
        MF_ADD_BACKEND("neon", mf_fp4_add_neon, mf_fp4_add_lanes_neon);
#if defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
    if (mf_cpu_usable(&features, MF_CPU_SVE) &&
        mf_fp4_add_sve != NULL && mf_fp4_add_lanes_sve != NULL)
        MF_ADD_BACKEND("sve", mf_fp4_add_sve, mf_fp4_add_lanes_sve);
#endif
#endif
#undef MF_ADD_BACKEND
    return count;
}

mf_fp4_backend mf_fp4_choose_backend(void) {
    mf_fp4_backend available[4];
    size_t count = mf_fp4_available_backends(available, sizeof(available) / sizeof(available[0]));
    if (count == 0) {
        mf_fp4_backend fallback = {"scalar", mf_fp4_add_scalar, mf_fp4_add_lanes_scalar};
        return fallback;
    }
    return available[count - 1];
}
