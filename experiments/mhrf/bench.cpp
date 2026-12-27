// Portable guest-visible CPU and memory microbenchmarks for MHRF.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

int main(int argc, char** argv) {
    double duration_s = 0.30;
    std::size_t memory_mib = 64;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--duration-ms" && i + 1 < argc)
            duration_s = std::max(0.05, std::stod(argv[++i]) / 1000.0);
        else if (arg == "--memory-mib" && i + 1 < argc)
            memory_mib = static_cast<std::size_t>(std::stoull(argv[++i]));
        else {
            std::cerr << "Usage: mhrf_bench [--duration-ms N] [--memory-mib N]\n";
            return 2;
        }
    }
    if (memory_mib < 8 || memory_mib > 512) {
        std::cerr << "memory-mib must be between 8 and 512\n";
        return 2;
    }

    std::uint64_t state = 0x9e3779b97f4a7c15ULL;
    std::uint64_t iterations = 0;
    volatile std::uint64_t cpu_sink = 0;
    const auto cpu_start = Clock::now();
    do {
        for (std::uint64_t i = 0; i < 65536; ++i) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state += i * 0x9e3779b97f4a7c15ULL;
            state = (state << 23) | (state >> 41);
            ++iterations;
        }
        cpu_sink = state;
    } while (elapsed(cpu_start) < duration_s);
    const double cpu_seconds = elapsed(cpu_start);

    const std::size_t bytes = memory_mib * 1024ULL * 1024ULL;
    const std::size_t count = bytes / sizeof(std::uint64_t);
    std::vector<std::uint64_t> memory(count);
    volatile std::uint64_t* write_ptr = memory.data();
    volatile const std::uint64_t* read_ptr = memory.data();

    std::uint64_t write_passes = 0;
    const auto write_start = Clock::now();
    do {
        const std::uint64_t seed = write_passes + 0x517cc1b727220a95ULL;
        for (std::size_t i = 0; i < count; ++i)
            write_ptr[i] = (static_cast<std::uint64_t>(i) ^ seed) * 0x9e3779b97f4a7c15ULL;
        ++write_passes;
    } while (elapsed(write_start) < duration_s);
    const double write_seconds = elapsed(write_start);
    const double write_gbs = static_cast<double>(bytes) * write_passes / write_seconds / 1.0e9;

    std::uint64_t read_passes = 0;
    volatile std::uint64_t memory_sink = 0;
    const auto read_start = Clock::now();
    do {
        std::uint64_t sum = 0;
        for (std::size_t i = 0; i < count; ++i) sum += read_ptr[i];
        memory_sink = sum;
        ++read_passes;
    } while (elapsed(read_start) < duration_s);
    const double read_seconds = elapsed(read_start);
    const double read_gbs = static_cast<double>(bytes) * read_passes / read_seconds / 1.0e9;

    std::cout << std::setprecision(8)
              << "{\"benchmark\":\"mhrf-portable-v1\","
              << "\"cpu_integer_iterations\":" << iterations << ","
              << "\"cpu_seconds\":" << cpu_seconds << ","
              << "\"cpu_integer_miter_s\":" << iterations / cpu_seconds / 1.0e6 << ","
              << "\"memory_working_set_bytes\":" << bytes << ","
              << "\"memory_write_passes\":" << write_passes << ","
              << "\"memory_write_seconds\":" << write_seconds << ","
              << "\"memory_write_gbs\":" << write_gbs << ","
              << "\"memory_read_passes\":" << read_passes << ","
              << "\"memory_read_seconds\":" << read_seconds << ","
              << "\"memory_read_gbs\":" << read_gbs << ","
              << "\"sink\":" << (static_cast<std::uint64_t>(cpu_sink) ^ memory_sink)
              << "}\n";
    return 0;
}
