#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <inttypes.h>

static constexpr uint64_t ITERATIONS_PER_SEGMENT = 30000000ULL;

static uint64_t segment(uint64_t index, uint64_t iterations) {
    uint64_t x = 0x9e3779b97f4a7c15ULL ^ (index * 0xd6e8feb86659fd93ULL);
    uint64_t sum = 0;
    for (uint64_t i = 0; i < iterations; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        x *= 0x2545F4914F6CDD1DULL;
        sum += x;
    }
    return sum ^ x;
}

int main(int argc, char **argv) {
    if (argc != 2 && argc != 3) return 2;
    const int segments = std::atoi(argv[1]);
    const uint64_t iterations = argc == 3
        ? static_cast<uint64_t>(std::strtoull(argv[2], nullptr, 10))
        : ITERATIONS_PER_SEGMENT;
    if (segments <= 0 || segments > 1024 || iterations == 0) return 2;
    const int tasks = std::getenv("SLURM_NTASKS")
        ? std::atoi(std::getenv("SLURM_NTASKS")) : 1;
    const int rank = std::getenv("SLURM_PROCID")
        ? std::atoi(std::getenv("SLURM_PROCID")) : 0;
    if (tasks <= 0 || rank < 0 || rank >= tasks) return 3;

    uint64_t hashes[1024] = {};
    const auto start = std::chrono::steady_clock::now();

    if (tasks == 1) {
        for (int i = 0; i < segments; ++i) {
            hashes[i] = segment(static_cast<uint64_t>(i), iterations);
        }
    } else {
        if (tasks != segments || rank >= segments) return 4;
        hashes[rank] = segment(static_cast<uint64_t>(rank), iterations);
    }

    const auto stop = std::chrono::steady_clock::now();
    const auto elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        stop - start).count();

    if (tasks == 1) {
        for (int i = 0; i < segments; ++i) {
            std::printf("RESULT %d %016" PRIx64 "\n", i, hashes[i]);
        }
    } else {
        std::printf("RESULT %d %016" PRIx64 "\n", rank, hashes[rank]);
    }
    std::printf("TASK_TIME %d %" PRId64 "\n", rank,
                static_cast<int64_t>(elapsed_ns));
    return 0;
}
