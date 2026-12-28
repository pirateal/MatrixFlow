#include "matrixflow_fp4_kernels.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rng_state = 0x12345678u;
static uint32_t next_random(void) {
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng_state = x;
    return x;
}

static int check_case(mf_fp4_backend backend, size_t n) {
    uint8_t *a = malloc(n ? n : 1), *b = malloc(n ? n : 1);
    uint8_t *expected_base16 = malloc(n ? n : 1), *actual_base16 = malloc(n ? n : 1);
    uint8_t *expected_lane = malloc(n ? n : 1), *actual_lane = malloc(n ? n : 1);
    uint8_t *expected_carry = malloc(n ? n : 1), *actual_carry = malloc(n ? n : 1);
    size_t i;
    int ok;
    if (!a || !b || !expected_base16 || !actual_base16 || !expected_lane ||
        !actual_lane || !expected_carry || !actual_carry) {
        free(a); free(b); free(expected_base16); free(actual_base16);
        free(expected_lane); free(actual_lane); free(expected_carry); free(actual_carry);
        return 0;
    }
    for (i = 0; i < n; ++i) { a[i] = (uint8_t)next_random(); b[i] = (uint8_t)next_random(); }
    mf_fp4_add_scalar(a, b, expected_base16, n);
    backend.add_base16(a, b, actual_base16, n);
    ok = memcmp(expected_base16, actual_base16, n) == 0;
    mf_fp4_add_lanes_scalar(a, b, expected_lane, expected_carry, n);
    backend.add_independent_lanes(a, b, actual_lane, actual_carry, n);
    ok = ok && memcmp(expected_lane, actual_lane, n) == 0 &&
         memcmp(expected_carry, actual_carry, n) == 0;
    for (i = 0; ok && i < n; ++i) if (actual_carry[i] & 0xfcu) ok = 0;
    free(a); free(b); free(expected_base16); free(actual_base16);
    free(expected_lane); free(actual_lane); free(expected_carry); free(actual_carry);
    return ok;
}

int main(void) {
    mf_fp4_backend backends[4];
    size_t backend_count = mf_fp4_available_backends(backends, 4);
    uint8_t a[65536], b[65536], expected_base16[65536], actual[65536];
    uint8_t expected_lane[65536], expected_carry[65536], actual_carry[65536];
    static const size_t lengths[] = {1,7,15,16,17,31,32,33,63,64,65,127,128,129,257,4096,65537};
    size_t i, k;
    if (backend_count == 0 || backend_count > 4) return 10;
    for (i = 0; i < 65536; ++i) { a[i] = (uint8_t)i; b[i] = (uint8_t)(i >> 8); }
    mf_fp4_add_scalar(a, b, expected_base16, 65536);
    mf_fp4_add_lanes_scalar(a, b, expected_lane, expected_carry, 65536);
    for (k = 0; k < backend_count; ++k) {
        mf_fp4_backend backend = backends[k];
        backend.add_base16(a, b, actual, 65536);
        if (memcmp(expected_base16, actual, 65536) != 0) {
            fprintf(stderr, "base-16 exhaustive pair test failed on %s\n", backend.name); return 1;
        }
        backend.add_independent_lanes(a, b, actual, actual_carry, 65536);
        if (memcmp(expected_lane, actual, 65536) != 0 ||
            memcmp(expected_carry, actual_carry, 65536) != 0) {
            fprintf(stderr, "independent FP4 lane exhaustive pair test failed on %s\n", backend.name); return 2;
        }
        for (i = 0; i < 65536; ++i) if (actual_carry[i] & 0xfcu) {
            fprintf(stderr, "invalid carry flag bits on %s\n", backend.name); return 3;
        }
        for (i = 0; i < sizeof(lengths)/sizeof(lengths[0]); ++i) {
            if (!check_case(backend, lengths[i])) {
                fprintf(stderr, "tail/random test failed at n=%zu on %s\n", lengths[i], backend.name); return 4;
            }
        }
        printf("backend %s: base-16 + independent FP4 lanes, 65,536 exhaustive pairs + %zu tail/random lengths PASS\n",
               backend.name, sizeof(lengths)/sizeof(lengths[0]));
    }
    {
        mf_fp4_backend selected = mf_fp4_choose_backend();
        printf("{\"schema\":\"matrixflow-fp4-simd-test-v2\",\"selected_backend\":\"%s\",\"backends_tested\":%zu,\"exhaustive_byte_pairs_per_backend\":65536,\"operations\":[\"base16_carry_add\",\"independent_lane_add_with_carry_flags\"],\"correctness\":\"passed\"}\n",
               selected.name, backend_count);
    }
    return 0;
}
