#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <inttypes.h>

static uint64_t segment(uint64_t index) {
    uint64_t x = 0x9e3779b97f4a7c15ULL ^ (index * 0xd6e8feb86659fd93ULL);
    uint64_t sum = 0;
    for (uint64_t i = 0; i < 30000000ULL; ++i) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        x *= 0x2545F4914F6CDD1DULL;
        sum += x;
    }
    return sum ^ x;
}
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    const int segments = std::atoi(argv[1]);
    const int tasks = std::getenv("SLURM_NTASKS") ? std::atoi(std::getenv("SLURM_NTASKS")) : 1;
    const int rank = std::getenv("SLURM_PROCID") ? std::atoi(std::getenv("SLURM_PROCID")) : 0;
    if (tasks == 1) {
        for (int i=0; i<segments; ++i) std::printf("RESULT %d %016" PRIx64 "\n",i,segment(i));
    } else {
        if (rank >= segments) return 3;
        std::printf("RESULT %d %016" PRIx64 "\n",rank,segment(rank));
    }
    return 0;
}
