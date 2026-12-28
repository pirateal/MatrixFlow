#include "matrixflow_cpu_features.h"
#include <string.h>

#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
static uint64_t mf_read_xcr0(void) {
    uint32_t eax = 0, edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}
#endif

#if defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#include <asm/hwcap.h>
#endif

void mf_detect_cpu_features(mf_cpu_features *out) {
    if (out == NULL) return;
    memset(out, 0, sizeof(*out));
#if defined(__x86_64__)
    out->architecture = "x86_64";
#elif defined(__i386__)
    out->architecture = "x86";
#elif defined(__aarch64__)
    out->architecture = "aarch64";
#elif defined(__arm__)
    out->architecture = "arm";
#elif defined(__riscv)
    out->architecture = "riscv";
#else
    out->architecture = "unknown";
#endif

#if defined(__x86_64__) || defined(__i386__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    unsigned int max_leaf = __get_cpuid_max(0, NULL);
    int osxsave = 0;
    if (max_leaf >= 1 && __get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        if (edx & bit_SSE2) out->feature_bits |= MF_CPU_SSE2;
        if (ecx & bit_SSE4_2) out->feature_bits |= MF_CPU_SSE42;
        if (ecx & bit_FMA) out->feature_bits |= MF_CPU_FMA;
        if (ecx & bit_AVX) out->feature_bits |= MF_CPU_AVX;
        osxsave = (ecx & bit_OSXSAVE) != 0;
    }
    if (osxsave) {
        out->xcr0 = mf_read_xcr0();
        if ((out->xcr0 & 0x6u) == 0x6u)
            out->os_state_bits |= MF_OS_AVX_STATE_ENABLED;
        if ((out->xcr0 & 0xE6u) == 0xE6u)
            out->os_state_bits |= MF_OS_AVX512_STATE_ENABLED;
        if ((out->xcr0 & ((uint64_t)3u << 17)) == ((uint64_t)3u << 17))
            out->os_state_bits |= MF_OS_AMX_XSTATE_ENABLED;
    }
    if (max_leaf >= 7) {
        __cpuid_count(7, 0, eax, ebx, ecx, edx);
        if (ebx & bit_BMI) out->feature_bits |= MF_CPU_BMI1;
        if (ebx & bit_AVX2) out->feature_bits |= MF_CPU_AVX2;
        if (ebx & bit_BMI2) out->feature_bits |= MF_CPU_BMI2;
        if (ebx & (1u << 16)) out->feature_bits |= MF_CPU_AVX512F;
        if (ebx & (1u << 30)) out->feature_bits |= MF_CPU_AVX512BW;
        if (ecx & (1u << 11)) out->feature_bits |= MF_CPU_AVX512VNNI;
        if (edx & (1u << 24)) out->feature_bits |= MF_CPU_AMX_TILE;
        if (edx & (1u << 25)) out->feature_bits |= MF_CPU_AMX_INT8;
        if (edx & (1u << 22)) out->feature_bits |= MF_CPU_AMX_BF16;
    }
#endif

#if defined(__linux__) && defined(__aarch64__)
    {
        unsigned long hwcap = getauxval(AT_HWCAP);
        unsigned long hwcap2 = getauxval(AT_HWCAP2);
#ifdef HWCAP_ASIMD
        if (hwcap & HWCAP_ASIMD) out->feature_bits |= MF_CPU_NEON;
#endif
#ifdef HWCAP_SVE
        if (hwcap & HWCAP_SVE) out->feature_bits |= MF_CPU_SVE;
#endif
#ifdef HWCAP2_SVE2
        if (hwcap2 & HWCAP2_SVE2) out->feature_bits |= MF_CPU_SVE2;
#endif
#ifdef HWCAP2_I8MM
        if (hwcap2 & HWCAP2_I8MM) out->feature_bits |= MF_CPU_I8MM;
#endif
#ifdef HWCAP2_BF16
        if (hwcap2 & HWCAP2_BF16) out->feature_bits |= MF_CPU_BF16;
#endif
    }
#elif defined(__aarch64__) && defined(__APPLE__)
    /* Advanced SIMD/NEON is mandatory in the AArch64 Apple execution environment. */
    out->feature_bits |= MF_CPU_NEON;
#endif
}

int mf_cpu_has(const mf_cpu_features *features, uint32_t feature_bit) {
    return features != NULL && (features->feature_bits & feature_bit) == feature_bit;
}

int mf_cpu_usable(const mf_cpu_features *features, uint32_t feature_bit) {
    if (!mf_cpu_has(features, feature_bit)) return 0;
#if defined(__x86_64__) || defined(__i386__)
    if (feature_bit & (MF_CPU_AVX | MF_CPU_AVX2 | MF_CPU_FMA))
        return (features->os_state_bits & MF_OS_AVX_STATE_ENABLED) != 0;
    if (feature_bit & (MF_CPU_AVX512F | MF_CPU_AVX512BW | MF_CPU_AVX512VNNI))
        return (features->os_state_bits & MF_OS_AVX512_STATE_ENABLED) != 0;
    /* AMX requires per-thread XSTATE permission on Linux; not claimed by this detector. */
    if (feature_bit & (MF_CPU_AMX_TILE | MF_CPU_AMX_INT8 | MF_CPU_AMX_BF16)) return 0;
#endif
    return 1;
}
