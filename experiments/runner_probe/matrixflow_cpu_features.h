#ifndef MATRIXFLOW_CPU_FEATURES_H
#define MATRIXFLOW_CPU_FEATURES_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *architecture;
    uint32_t feature_bits;
    uint32_t os_state_bits;
    uint64_t xcr0;
} mf_cpu_features;

enum {
    MF_CPU_SSE2       = 1u << 0,
    MF_CPU_SSE42      = 1u << 1,
    MF_CPU_AVX        = 1u << 2,
    MF_CPU_AVX2       = 1u << 3,
    MF_CPU_FMA        = 1u << 4,
    MF_CPU_BMI1       = 1u << 5,
    MF_CPU_BMI2       = 1u << 6,
    MF_CPU_AVX512F    = 1u << 7,
    MF_CPU_AVX512BW   = 1u << 8,
    MF_CPU_AVX512VNNI = 1u << 9,
    MF_CPU_AMX_TILE   = 1u << 10,
    MF_CPU_AMX_INT8   = 1u << 11,
    MF_CPU_AMX_BF16   = 1u << 12,
    MF_CPU_NEON       = 1u << 16,
    MF_CPU_SVE        = 1u << 17,
    MF_CPU_SVE2       = 1u << 18,
    MF_CPU_I8MM       = 1u << 19,
    MF_CPU_BF16       = 1u << 20
};
enum {
    MF_OS_AVX_STATE_ENABLED    = 1u << 0,
    MF_OS_AVX512_STATE_ENABLED = 1u << 1,
    MF_OS_AMX_XSTATE_ENABLED   = 1u << 2
};
void mf_detect_cpu_features(mf_cpu_features *out);
int mf_cpu_has(const mf_cpu_features *features, uint32_t feature_bit);
/* Use this, not mf_cpu_has(), before selecting an ISA-specific kernel. */
int mf_cpu_usable(const mf_cpu_features *features, uint32_t feature_bit);
#ifdef __cplusplus
}
#endif
#endif
