#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "quants.h"
#include "ggml-quants.h"

#define KQ 256
#define REPS 9

static uint32_t state = 0x4d46504bu;
static volatile float benchmark_sink;
static uint32_t rnd(void) {
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    return state;
}
static double now_s(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
static float half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 31u, mant = h & 1023u, u;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            int e = -14;
            while ((mant & 1024u) == 0) { mant <<= 1; --e; }
            mant &= 1023u;
            u = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f; memcpy(&f, &u, sizeof(f)); return f;
}
static void unpack_scale_min(const uint8_t packed[12], uint8_t scales[8], uint8_t mins[8]) {
    for (int j = 0; j < 8; ++j) {
        if (j < 4) {
            scales[j] = packed[j] & 0x3fu;
            mins[j] = packed[j + 4] & 0x3fu;
        } else {
            scales[j] = (uint8_t)((packed[j + 4] & 0x0fu) | ((packed[j - 4] >> 6) << 4));
            mins[j] = (uint8_t)((packed[j + 4] >> 4) | ((packed[j] >> 6) << 4));
        }
    }
}
static __attribute__((noinline)) float matrixflow_dot_q4k_q8k(const block_q4_K *x, const block_q8_K *y, int nb) {
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        uint8_t scales[8], mins[8];
        unpack_scale_min(x[b].scales, scales, mins);
        int32_t scaled_dot = 0;
        int32_t min_dot = 0;
        for (int group = 0; group < 8; ++group) {
            int32_t dot = 0, sum = 0;
            for (int k = 0; k < 32; ++k) {
                int index = group * 32 + k;
                int q4;
                int chunk = index / 64;
                int within = index % 64;
                uint8_t packed = x[b].qs[chunk * 32 + (within % 32)];
                q4 = (within < 32) ? (packed & 0x0f) : (packed >> 4);
                int q8 = y[b].qs[index];
                dot += q4 * q8;
                sum += q8;
            }
            scaled_dot += (int32_t)scales[group] * dot;
            min_dot += (int32_t)mins[group] * sum;
        }
        float d = half_to_float(x[b].d);
        float dmin = half_to_float(x[b].dmin);
        total += d * y[b].d * (float)scaled_dot - dmin * y[b].d * (float)min_dot;
    }
    return total;
}
static __attribute__((noinline)) float ggml_dot_q4k_q8k(const block_q4_K *x, const block_q8_K *y, int nb) {
    const int64_t n = (int64_t)nb * KQ;
    float *dx = malloc((size_t)n * sizeof(float));
    float *dy = malloc((size_t)n * sizeof(float));
    if (!dx || !dy) { free(dx); free(dy); return NAN; }
    dequantize_row_q4_K(x, dx, n);
    dequantize_row_q8_K(y, dy, n);
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) sum += (double)dx[i] * (double)dy[i];
    free(dx); free(dy);
    return (float)sum;
}

int main(int argc, char **argv) {
    int nb = argc > 1 ? atoi(argv[1]) : 2048;
    if (nb < 1 || nb > 65536) return 2;
    int64_t n = (int64_t)nb * KQ;
    float *a = malloc((size_t)n * sizeof(float));
    float *b = malloc((size_t)n * sizeof(float));
    block_q4_K *qa = calloc((size_t)nb, sizeof(*qa));
    block_q8_K *qb = calloc((size_t)nb, sizeof(*qb));
    if (!a || !b || !qa || !qb) return 2;
    for (int64_t i = 0; i < n; ++i) {
        a[i] = ((int)(rnd() % 20001) - 10000) / 4000.0f;
        b[i] = ((int)(rnd() % 20001) - 10000) / 5000.0f;
    }
    quantize_row_q4_K(a, qa, n);
    quantize_row_q8_K(b, qb, n);
    float ref = ggml_dot_q4k_q8k(qa, qb, nb);
    float got = matrixflow_dot_q4k_q8k(qa, qb, nb);
    float tolerance = fmaxf(1e-3f, fabsf(ref) * 4e-5f);
    if (!isfinite(ref) || !isfinite(got) || fabsf(ref - got) > tolerance) {
        fprintf(stderr, "Q4_K mismatch: MatrixFlow %.9g GGML %.9g delta %.9g tolerance %.9g\n",
                got, ref, got - ref, tolerance);
        return 3;
    }
    double mt[REPS], gt[REPS];
    for (int r = 0; r < REPS; ++r) {
        double t = now_s();
        got = matrixflow_dot_q4k_q8k(qa, qb, nb);
        benchmark_sink = got;
        mt[r] = (now_s() - t) * 1e3;
        t = now_s();
        float check = ggml_dot_q4k_q8k(qa, qb, nb);
        benchmark_sink = check;
        gt[r] = (now_s() - t) * 1e3;
        if (fabsf(check - ref) > tolerance) return 4;
    }
    for (int i = 0; i < REPS; ++i) for (int j = i + 1; j < REPS; ++j) {
        if (mt[j] < mt[i]) { double z = mt[i]; mt[i] = mt[j]; mt[j] = z; }
        if (gt[j] < gt[i]) { double z = gt[i]; gt[i] = gt[j]; gt[j] = z; }
    }
    printf("{\"schema\":\"matrixflow-q4-k-dot-v1\",\"blocks\":%d,\"elements\":%lld,"
           "\"result\":%.9g,\"matrixflow_median_ms\":%.6f,"
           "\"ggml_dequant_reference_median_ms\":%.6f,\"speedup_vs_dequant_reference\":%.6f}\n",
           nb, (long long)n, ref, mt[REPS / 2], gt[REPS / 2],
           gt[REPS / 2] / mt[REPS / 2]);
    free(a); free(b); free(qa); free(qb);
    return 0;
}
