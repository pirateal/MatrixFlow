#define main matrixflow_fp4_logic_fabric_benchmark_main
#include "fp4_logic_fabric.c"
#undef main

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    uint64_t start = (uint64_t)strtoull(argv[1], NULL, 10);
    size_t n = (size_t)strtoull(argv[2], NULL, 10);
    uint32_t seed = (uint32_t)strtoul(argv[3], NULL, 10);
    if (!n || n > 1048576u) return 2;
    if (!check_gates() || !check_cpu()) {
        fprintf(stderr, "FP4 fabric exhaustive logic/CPU checks failed\n");
        return 3;
    }
    uint8_t *output = (uint8_t *)calloc(n, sizeof(uint8_t));
    if (!output) return 4;
    double elapsed = 0.0;
    int rc = matrixflow_fp4_compute_shard(start, n, seed, 3, 1, output, &elapsed);
    if (rc != 0) {
        free(output);
        fprintf(stderr, "matrixflow_fp4_compute_shard failed: %d\n", rc);
        return 5;
    }
    unsigned long long sum = 0, carries = 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t a = (uint8_t)(fp4_sample(start + i, seed, UINT32_C(0x243f6a88)) & 15u);
        uint8_t b = (uint8_t)(fp4_sample(start + i, seed, UINT32_C(0x85a308d3)) & 15u);
        uint8_t op = (uint8_t)(fp4_sample(start + i, seed, UINT32_C(0x13198a2e)) & 3u);
        uint8_t expected = refalu(a, b, op);
        if (output[i] != expected) {
            fprintf(stderr, "reference mismatch at %zu: got=%u expected=%u\n",
                    i, output[i], expected);
            free(output);
            return 6;
        }
        sum += output[i];
        if (op == 0u && (unsigned)a + (unsigned)b > 15u) carries++;
    }
    uint64_t digest = hash8(output, n);
    printf("{\"start\":%" PRIu64 ",\"cells\":%zu,\"seed\":%" PRIu32
           ",\"sum\":%llu,\"carry_count\":%llu,"
           "\"fnv1a64\":\"%016" PRIx64 "\","
           "\"fabric_checks\":true,\"cpu_model_checks\":true,"
           "\"reference_match\":true,\"kernel_seconds\":%.9f}\n",
           start, n, seed, sum, carries, digest, elapsed);
    free(output);
    return 0;
}
