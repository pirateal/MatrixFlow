#include "matrixflow_cpu_features.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    mf_cpu_features f;
    memset(&f, 0, sizeof(f));
#if defined(__x86_64__) || defined(__i386__)
    f.feature_bits = MF_CPU_AVX | MF_CPU_AVX2 | MF_CPU_FMA |
                     MF_CPU_AVX512F | MF_CPU_AMX_TILE;
    if (!mf_cpu_has(&f, MF_CPU_AVX2)) return 1;
    if (mf_cpu_usable(&f, MF_CPU_AVX2)) return 2;
    f.os_state_bits |= MF_OS_AVX_STATE_ENABLED;
    if (!mf_cpu_usable(&f, MF_CPU_AVX2) || !mf_cpu_usable(&f, MF_CPU_FMA)) return 3;
    if (mf_cpu_usable(&f, MF_CPU_AVX512F)) return 4;
    f.os_state_bits |= MF_OS_AVX512_STATE_ENABLED;
    if (!mf_cpu_usable(&f, MF_CPU_AVX512F)) return 5;
    if (mf_cpu_usable(&f, MF_CPU_AMX_TILE)) return 6;
#elif defined(__aarch64__)
    f.feature_bits = MF_CPU_NEON | MF_CPU_SVE | MF_CPU_SVE2 | MF_CPU_I8MM | MF_CPU_BF16;
    if (!mf_cpu_usable(&f, MF_CPU_NEON) || !mf_cpu_usable(&f, MF_CPU_SVE2)) return 7;
    if (mf_cpu_usable(&f, MF_CPU_AVX2)) return 8;
#else
    f.feature_bits = MF_CPU_NEON;
    if (!mf_cpu_usable(&f, MF_CPU_NEON)) return 9;
#endif
    puts("MatrixFlow CPU feature-dispatch API tests: PASS");
    return 0;
}
