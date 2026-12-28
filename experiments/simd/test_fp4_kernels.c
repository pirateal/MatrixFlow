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
    uint8_t *expected = malloc(n ? n : 1), *actual = malloc(n ? n : 1);
    size_t i;
    int ok;
    if (!a || !b || !expected || !actual) {
        free(a); free(b); free(expected); free(actual); return 0;
    }
    for (i = 0; i < n; ++i) { a[i] = (uint8_t)next_random(); b[i] = (uint8_t)next_random(); }
    mf_fp4_add_scalar(a, b, expected, n);
    backend.add(a, b, actual, n);
    ok = memcmp(expected, actual, n) == 0;
    free(a); free(b); free(expected); free(actual);
    return ok;
}
int main(void) {
    mf_fp4_backend backends[4];
    size_t backend_count = mf_fp4_available_backends(backends, 4);
    uint8_t a[65536], b[65536], expected[65536], actual[65536];
    static const size_t lengths[] = {1,7,15,16,17,31,32,33,63,64,65,127,128,129,257,4096,65537};
    size_t i, k;
    if (backend_count == 0 || backend_count > 4) return 10;
    for (i = 0; i < 65536; ++i) { a[i] = (uint8_t)i; b[i] = (uint8_t)(i >> 8); }
    mf_fp4_add_scalar(a, b, expected, 65536);
    for (k = 0; k < backend_count; ++k) {
        mf_fp4_backend backend = backends[k];
        backend.add(a, b, actual, 65536);
        if (memcmp(expected, actual, 65536) != 0) {
            fprintf(stderr, "exhaustive packed-byte pair test failed on %s\n", backend.name); return 1;
        }
        for (i = 0; i < sizeof(lengths)/sizeof(lengths[0]); ++i) {
            if (!check_case(backend, lengths[i])) {
                fprintf(stderr, "tail/random test failed at n=%zu on %s\n", lengths[i], backend.name); return 2;
            }
        }
        printf("backend %s: 65,536 exhaustive pairs + %zu tail/random lengths PASS\n",
               backend.name, sizeof(lengths)/sizeof(lengths[0]));
    }
    {
        mf_fp4_backend selected = mf_fp4_choose_backend();
        printf("{\"schema\":\"matrixflow-fp4-simd-test-v1\",\"selected_backend\":\"%s\",\"backends_tested\":%zu,\"exhaustive_byte_pairs_per_backend\":65536,\"correctness\":\"passed\"}\n",
               selected.name, backend_count);
    }
    return 0;
}
