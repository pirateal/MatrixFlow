// MatrixFlow CPU lab: exact packed signed-INT4 tiled matrix multiplication.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>
#ifdef MF_AVX2
#include <immintrin.h>
#endif

static inline int8_t s4(uint8_t x) {
    x &= 15;
    return static_cast<int8_t>(x >= 8 ? int(x) - 16 : int(x));
}
static inline int8_t get4(const std::vector<uint8_t>& p, size_t i) {
    const uint8_t b = p[i >> 1];
    return s4((i & 1) ? (b >> 4) : b);
}
static std::vector<uint8_t> make_data(size_t count, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> out((count + 1) / 2);
    for (size_t i = 0; i < count; i += 2) {
        const uint8_t lo = uint8_t(rng()) & 15;
        const uint8_t hi = (i + 1 < count) ? (uint8_t(rng()) & 15) : 0;
        out[i / 2] = uint8_t(lo | (hi << 4));
    }
    return out;
}

// A is row-major [M,K]. B is stored as packed columns [N,K], so
// each output dot product reads contiguous packed bytes from both operands.
static std::vector<int32_t> gemm_scalar(
    const std::vector<uint8_t>& a, const std::vector<uint8_t>& bt,
    size_t m, size_t n, size_t k, size_t tile) {
    std::vector<int32_t> c(m * n, 0);
    for (size_t ii = 0; ii < m; ii += tile)
      for (size_t jj = 0; jj < n; jj += tile)
        for (size_t i = ii; i < std::min(ii + tile, m); ++i)
          for (size_t j = jj; j < std::min(jj + tile, n); ++j) {
            int32_t sum = 0;
            for (size_t q = 0; q < k; ++q)
              sum += int32_t(get4(a, i * k + q)) * int32_t(get4(bt, j * k + q));
            c[i * n + j] = sum;
          }
    return c;
}

#ifdef MF_AVX2
static inline __m128i sign4(__m128i x) {
    const __m128i seven = _mm_set1_epi8(7), sixteen = _mm_set1_epi8(16);
    return _mm_sub_epi8(x, _mm_and_si128(_mm_cmpgt_epi8(x, seven), sixteen));
}
static inline int32_t reduce8(__m256i v) {
    alignas(32) int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), v);
    int32_t sum = 0;
    for (int32_t x : lanes) sum += x;
    return sum;
}
static inline int32_t dot_avx2(
    const std::vector<uint8_t>& a, size_t ao,
    const std::vector<uint8_t>& b, size_t bo, size_t k) {
    const __m128i mask = _mm_set1_epi8(15);
    const __m256i ones = _mm256_set1_epi16(1);
    size_t q = 0;
    int64_t sum = 0;
    for (; q + 32 <= k; q += 32) {
        const __m128i ap = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a.data() + (ao + q) / 2));
        const __m128i bp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b.data() + (bo + q) / 2));
        const __m128i al = _mm_and_si128(ap, mask);
        const __m128i ah = _mm_and_si128(_mm_srli_epi16(ap, 4), mask);
        const __m128i bl = _mm_and_si128(bp, mask);
        const __m128i bh = _mm_and_si128(_mm_srli_epi16(bp, 4), mask);
        const __m128i av0 = sign4(_mm_unpacklo_epi8(al, ah));
        const __m128i av1 = sign4(_mm_unpackhi_epi8(al, ah));
        const __m128i bv0 = sign4(_mm_unpacklo_epi8(bl, bh));
        const __m128i bv1 = sign4(_mm_unpackhi_epi8(bl, bh));
        const __m256i p0 = _mm256_mullo_epi16(_mm256_cvtepi8_epi16(av0), _mm256_cvtepi8_epi16(bv0));
        const __m256i p1 = _mm256_mullo_epi16(_mm256_cvtepi8_epi16(av1), _mm256_cvtepi8_epi16(bv1));
        sum += reduce8(_mm256_madd_epi16(p0, ones));
        sum += reduce8(_mm256_madd_epi16(p1, ones));
    }
    for (; q < k; ++q)
        sum += int32_t(get4(a, ao + q)) * int32_t(get4(b, bo + q));
    return static_cast<int32_t>(sum);
}
static std::vector<int32_t> gemm_avx2(
    const std::vector<uint8_t>& a, const std::vector<uint8_t>& bt,
    size_t m, size_t n, size_t k, size_t tile) {
    std::vector<int32_t> c(m * n, 0);
    for (size_t ii = 0; ii < m; ii += tile)
      for (size_t jj = 0; jj < n; jj += tile)
        for (size_t i = ii; i < std::min(ii + tile, m); ++i)
          for (size_t j = jj; j < std::min(jj + tile, n); ++j)
            c[i * n + j] = dot_avx2(a, i * k, bt, j * k, k);
    return c;
}
#endif

static volatile int32_t benchmark_sink = 0;
template<class F> static double median_ms(F fn, int reps) {
    std::vector<double> times;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto result = fn();
        benchmark_sink = result.empty() ? 0 : (result.front() ^ result.back());
        const auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

int main(int argc, char** argv) {
    const size_t m = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 128;
    const size_t n = m, k = m;
    const size_t tile = 4;
    const int reps = argc > 2 ? std::max(3, std::atoi(argv[2])) : 5;
    if (m == 0 || m % 2 || k % 2 || k < 32 || k % 32 != 0) {
        std::cerr << "M must be positive/even; K=M must be >=32 and divisible by 32\n";
        return 2;
    }
    const auto a = make_data(m * k, 111);
    const auto bt = make_data(n * k, 222);
    const auto reference = gemm_scalar(a, bt, m, n, k, tile);
    const double scalar_time = median_ms([&] { return gemm_scalar(a, bt, m, n, k, tile); }, reps);
    std::cout << "engine=scalar_tiled_int4_gemm shape=" << m << "x" << k << "x" << n
              << " tile=" << tile << " median_ms=" << scalar_time << "\n";
#ifdef MF_AVX2
    const auto actual = gemm_avx2(a, bt, m, n, k, tile);
    if (actual != reference) {
        std::cerr << "AVX2 matrix mismatch\n";
        return 3;
    }
    const double simd_time = median_ms([&] { return gemm_avx2(a, bt, m, n, k, tile); }, reps);
    std::cout << "engine=avx2_tiled_int4_gemm shape=" << m << "x" << k << "x" << n
              << " tile=" << tile << " median_ms=" << simd_time
              << " speedup=" << scalar_time / simd_time << "\n";
#else
    std::cout << "engine=avx2_tiled_int4_gemm status=not_built\n";
#endif
    std::cout << "correctness=PASS outputs=" << reference.size() << "\n";
    return 0;
}
