#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <inttypes.h>
#include <cstdlib>

static uint64_t segment(uint64_t index, uint64_t iterations) {
    double a = 0.125 + static_cast<double>(index) * 0.03125;
    double b = 0.75 + static_cast<double>(index) * 0.015625;
    double c = 0.5 + static_cast<double>(index) * 0.0078125;
    for (uint64_t i = 0; i < iterations; ++i) {
        a = std::fma(a, 1.0000000000000002, b * 0.0000001);
        b = std::fma(b, 0.9999999999999998, c * 0.0000001);
        c = std::fma(c, 0.9999999999999999, a * 0.0000001);
    }
    uint64_t bits = 0;
    std::memcpy(&bits, &c, sizeof(bits));
    return bits;
}
int main(int argc, char **argv) {
    if (argc != 3) return 2;
    const int segments = std::atoi(argv[1]);
    const uint64_t iterations = std::strtoull(argv[2], nullptr, 10);
    const int tasks = std::getenv("SLURM_NTASKS") ? std::atoi(std::getenv("SLURM_NTASKS")) : 1;
    const int rank = std::getenv("SLURM_PROCID") ? std::atoi(std::getenv("SLURM_PROCID")) : 0;
    if (segments <= 0 || segments > 128 || iterations == 0 || tasks <= 0 || rank < 0 || rank >= tasks) return 3;
    const auto start = std::chrono::steady_clock::now();
    for (int i = rank; i < segments; i += tasks) {
        const uint64_t result = segment(static_cast<uint64_t>(i), iterations);
        std::printf("RESULT %d %016" PRIx64 "\n", i, result);
    }
    const auto stop = std::chrono::steady_clock::now();
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
    std::printf("TASK_TIME %d %" PRId64 "\n", rank, static_cast<int64_t>(elapsed));
    return 0;
}
