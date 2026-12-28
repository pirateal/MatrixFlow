#include "matrixflow_cpu_features.h"
#include <stdio.h>
#include <stddef.h>
struct feature_name { const char *name; uint32_t bit; };
static const struct feature_name features[] = {
    {"sse2", MF_CPU_SSE2}, {"sse4_2", MF_CPU_SSE42}, {"avx", MF_CPU_AVX},
    {"avx2", MF_CPU_AVX2}, {"fma", MF_CPU_FMA}, {"bmi1", MF_CPU_BMI1},
    {"bmi2", MF_CPU_BMI2}, {"avx512f", MF_CPU_AVX512F},
    {"avx512bw", MF_CPU_AVX512BW}, {"avx512_vnni", MF_CPU_AVX512VNNI},
    {"amx_tile", MF_CPU_AMX_TILE}, {"amx_int8", MF_CPU_AMX_INT8},
    {"amx_bf16", MF_CPU_AMX_BF16}, {"neon", MF_CPU_NEON},
    {"sve", MF_CPU_SVE}, {"sve2", MF_CPU_SVE2}, {"i8mm", MF_CPU_I8MM},
    {"bf16", MF_CPU_BF16}
};
int main(void) {
    mf_cpu_features f;
    size_t i, n = sizeof(features) / sizeof(features[0]);
    mf_detect_cpu_features(&f);
    printf("{\"schema\":\"matrixflow-cpu-features-v1\",\"architecture\":\"%s\",\"hardware_features\":{", f.architecture);
    for (i = 0; i < n; ++i)
        printf("%s\"%s\":%s", i ? "," : "", features[i].name,
               mf_cpu_has(&f, features[i].bit) ? "true" : "false");
    printf("},\"usable_features\":{");
    for (i = 0; i < n; ++i)
        printf("%s\"%s\":%s", i ? "," : "", features[i].name,
               mf_cpu_usable(&f, features[i].bit) ? "true" : "false");
    printf("},\"os_state\":{\"avx_state_enabled\":%s,\"avx512_state_enabled\":%s,\"amx_xstate_enabled\":%s},\"xcr0\":\"0x%016llx\"}\n",
        (f.os_state_bits & MF_OS_AVX_STATE_ENABLED) ? "true" : "false",
        (f.os_state_bits & MF_OS_AVX512_STATE_ENABLED) ? "true" : "false",
        (f.os_state_bits & MF_OS_AMX_XSTATE_ENABLED) ? "true" : "false",
        (unsigned long long)f.xcr0);
    return 0;
}
