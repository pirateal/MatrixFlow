#define main matrixflow_fp4_logic_fabric_benchmark_main
#include "fp4_logic_fabric.c"
#undef main

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    size_t n = (size_t)strtoull(argv[1], NULL, 10);
    unsigned seed = (unsigned)strtoul(argv[2], NULL, 10);
    if (!n || n > 20000000u) return 2;
    uint64_t hash = UINT64_C(1469598103934665603);
    unsigned long long sum = 0, carries = 0;
    uint8_t packed = 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t a = (uint8_t)((i * 17u + seed * 3u + (i >> 4)) & 15u);
        uint8_t b = (uint8_t)((i * 29u + seed * 7u + (i >> 3)) & 15u);
        uint8_t value = gatealu(a, b, 0);
        sum += value;
        carries += (unsigned)(a + b > 15u);
        if ((i & 1u) == 0) packed = (uint8_t)(value << 4);
        else {
            packed |= value;
            hash ^= packed;
            hash *= UINT64_C(1099511628211);
        }
    }
    if (n & 1u) { hash ^= packed; hash *= UINT64_C(1099511628211); }
    printf("{\"cells\":%zu,\"seed\":%u,\"sum\":%llu,\"carry_count\":%llu,\"packed_fnv1a64\":\"%016" PRIx64 "\"}\n",
           n, seed, sum, carries, hash);
    return 0;
}
