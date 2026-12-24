// MatrixFlow Pass 5: cache-aware FP32 matrix multiplication reference kernels.
// Build: c++ -O3 -std=c++17 -Wall -Wextra -pedantic cpu_cache_kernel.cpp -o cpu_cache_kernel
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

using Clock = std::chrono::steady_clock;
using Vec = std::vector<float>;

static std::size_t detect_l2_bytes() {
#if defined(__linux__)
    for (int i = 0; i < 16; ++i) {
        const std::string base = "/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(i) + "/";
        std::ifstream level_file(base + "level"), type_file(base + "type"), size_file(base + "size");
        int level = 0; std::string type, size;
        if (!(level_file >> level) || !(type_file >> type) || !(size_file >> size)) continue;
        if (level != 2 || (type != "Unified" && type != "Data")) continue;
        std::size_t multiplier = 1;
        if (!size.empty() && (size.back() == 'K' || size.back() == 'k')) multiplier = 1024;
        else if (!size.empty() && (size.back() == 'M' || size.back() == 'm')) multiplier = 1024 * 1024;
        if (multiplier != 1) size.pop_back();
        try { return static_cast<std::size_t>(std::stoull(size)) * multiplier; }
        catch (...) { continue; }
    }
#endif
    return 256 * 1024; // conservative fallback; reported as estimated
}

static bool has_avx2() {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

static void matmul_reference(const Vec& a, const Vec& b, Vec& c, int n) {
    std::fill(c.begin(), c.end(), 0.0f);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            const float aik = a[static_cast<std::size_t>(i) * n + k];
            const std::size_t brow = static_cast<std::size_t>(k) * n;
            const std::size_t crow = static_cast<std::size_t>(i) * n;
            for (int j = 0; j < n; ++j) c[crow + j] += aik * b[brow + j];
        }
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
__attribute__((target("avx2")))
static void matmul_blocked_avx2(const Vec& a, const Vec& b, Vec& c, int n, int tile) {
    std::fill(c.begin(), c.end(), 0.0f);
    for (int ii = 0; ii < n; ii += tile)
      for (int kk = 0; kk < n; kk += tile)
        for (int jj = 0; jj < n; jj += tile) {
          const int imax = std::min(ii + tile, n);
          const int kmax = std::min(kk + tile, n);
          const int jmax = std::min(jj + tile, n);
          for (int i = ii; i < imax; ++i) {
            const std::size_t row = static_cast<std::size_t>(i) * n;
            for (int k = kk; k < kmax; ++k) {
              const __m256 av = _mm256_set1_ps(a[row + k]);
              const std::size_t brow = static_cast<std::size_t>(k) * n;
              int j = jj;
              for (; j + 8 <= jmax; j += 8) {
                const __m256 bv = _mm256_loadu_ps(&b[brow + j]);
                const __m256 cv = _mm256_loadu_ps(&c[row + j]);
                _mm256_storeu_ps(&c[row + j], _mm256_add_ps(cv, _mm256_mul_ps(av, bv)));
              }
              for (; j < jmax; ++j) c[row + j] += a[row + k] * b[brow + j];
            }
          }
        }
}
#endif

static void matmul_blocked(const Vec& a, const Vec& b, Vec& c, int n, int tile, bool avx2) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    if (avx2) { matmul_blocked_avx2(a, b, c, n, tile); return; }
#else
    (void)avx2;
#endif
    std::fill(c.begin(), c.end(), 0.0f);
    for (int ii = 0; ii < n; ii += tile)
      for (int kk = 0; kk < n; kk += tile)
        for (int jj = 0; jj < n; jj += tile) {
          const int imax = std::min(ii + tile, n), kmax = std::min(kk + tile, n), jmax = std::min(jj + tile, n);
          for (int i = ii; i < imax; ++i) {
            const std::size_t row = static_cast<std::size_t>(i) * n;
            for (int k = kk; k < kmax; ++k) {
              const float av = a[row + k]; const std::size_t brow = static_cast<std::size_t>(k) * n;
              for (int j = jj; j < jmax; ++j) c[row + j] += av * b[brow + j];
            }
          }
        }
}

static double median(std::vector<double> x) {
    std::sort(x.begin(), x.end()); return x[x.size() / 2];
}
static double time_ms(void (*fn)(const Vec&, const Vec&, Vec&, int), const Vec& a, const Vec& b, Vec& c, int n, int reps) {
    std::vector<double> samples;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = Clock::now(); fn(a, b, c, n); const auto t1 = Clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return median(samples);
}

int main(int argc, char** argv) {
    int n = 256, reps = 5;
    bool smoke = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--smoke") smoke = true;
        else if (arg == "--n" && i + 1 < argc) n = std::atoi(argv[++i]);
        else if (arg == "--repeats" && i + 1 < argc) reps = std::atoi(argv[++i]);
    }
    if (smoke) { n = 96; reps = 3; }
    if (n <= 0 || reps <= 0) { std::cerr << "invalid n/repeats\n"; return 2; }
    const std::size_t count = static_cast<std::size_t>(n) * n;
    Vec a(count), b(count), reference(count), result(count);
    uint32_t seed = 1234567;
    auto randf = [&seed]() { seed = seed * 1664525u + 1013904223u; return (static_cast<float>((seed >> 8) & 0xffff) / 32768.0f) - 1.0f; };
    for (std::size_t i = 0; i < count; ++i) { a[i] = randf(); b[i] = randf(); }

    const std::size_t l2 = detect_l2_bytes();
    const std::size_t working_bytes = l2 * 3 / 4;
    int auto_tile = static_cast<int>(std::sqrt(static_cast<double>(working_bytes) / (3.0 * sizeof(float))));
    auto_tile = std::max(8, std::min(128, (auto_tile / 8) * 8));
    auto_tile = std::min(auto_tile, n);
    const bool avx2 = has_avx2();

    matmul_reference(a, b, reference, n);
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "{\"n\":" << n << ",\"l2_bytes\":" << l2 << ",\"l2_source\":\""
#if defined(__linux__)
              << "linux_sysfs"
#else
              << "fallback_estimate"
#endif
              << "\",\"avx2\":" << (avx2 ? "true" : "false") << ",\"auto_tile\":" << auto_tile;
    std::vector<int> tiles{16, 32, 64, auto_tile};
    std::sort(tiles.begin(), tiles.end()); tiles.erase(std::unique(tiles.begin(), tiles.end()), tiles.end());
    std::cout << ",\"results\":[";
    bool first = true;
    for (int tile : tiles) {
        if (tile > n) continue;
        matmul_blocked(a, b, result, n, tile, avx2);
        float max_error = 0.0f;
        for (std::size_t i = 0; i < count; ++i) max_error = std::max(max_error, std::fabs(reference[i] - result[i]));
        const double ref_ms = time_ms(matmul_reference, a, b, reference, n, reps);
        const double blocked_ms = time_ms([&](const Vec& x, const Vec& y, Vec& z, int dim) {}, a,b,result,n,1); // replaced below
        (void)blocked_ms;
        std::vector<double> samples;
        for (int r = 0; r < reps; ++r) { const auto t0=Clock::now(); matmul_blocked(a,b,result,n,tile,avx2); const auto t1=Clock::now(); samples.push_back(std::chrono::duration<double,std::milli>(t1-t0).count()); }
        const double fast_ms = median(samples);
        if (!first) std::cout << ","; first = false;
        std::cout << "{\"tile\":" << tile << ",\"max_error\":" << max_error << ",\"reference_ms\":" << ref_ms << ",\"blocked_ms\":" << fast_ms << ",\"speedup\":" << (ref_ms / fast_ms) << "}";
    }
    std::cout << "]}\n";
    return 0;
}
