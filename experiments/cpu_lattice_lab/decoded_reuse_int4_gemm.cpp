// MatrixFlow CPU lab: decode packed signed INT4 once, then reuse decoded tiles.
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
    return static_cast<int8_t>(x >= 8 ? int(x) - 16 : x);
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
static std::vector<int8_t> unpack(const std::vector<uint8_t>& p, size_t count) {
    std::vector<int8_t> out(count);
    for (size_t i = 0; i < count; ++i) {
        const uint8_t b = p[i >> 1];
        out[i] = s4((i & 1) ? (b >> 4) : b);
    }
    return out;
}
static std::vector<int32_t> gemm_packed_ref(
    const std::vector<uint8_t>& a, const std::vector<uint8_t>& bt,
    size_t m, size_t n, size_t k, size_t tile) {
    std::vector<int32_t> c(m * n, 0);
    for (size_t ii = 0; ii < m; ii += tile)
      for (size_t jj = 0; jj < n; jj += tile)
        for (size_t i = ii; i < std::min(ii + tile, m); ++i)
          for (size_t j = jj; j < std::min(jj + tile, n); ++j) {
            int32_t sum = 0;
            for (size_t q = 0; q < k; ++q) {
                const size_t ai = i * k + q, bi = j * k + q;
                const uint8_t ab = a[ai >> 1], bb = bt[bi >> 1];
                sum += int32_t(s4((ai & 1) ? (ab >> 4) : ab)) *
                       int32_t(s4((bi & 1) ? (bb >> 4) : bb));
            }
            c[i * n + j] = sum;
          }
    return c;
}
static std::vector<int32_t> gemm_decoded_scalar(
    const std::vector<int8_t>& a, const std::vector<int8_t>& bt,
    size_t m, size_t n, size_t k, size_t tile) {
    std::vector<int32_t> c(m * n, 0);
    for (size_t ii = 0; ii < m; ii += tile)
      for (size_t jj = 0; jj < n; jj += tile)
        for (size_t i = ii; i < std::min(ii + tile, m); ++i)
          for (size_t j = jj; j < std::min(jj + tile, n); ++j) {
            int32_t sum = 0;
            for (size_t q = 0; q < k; ++q)
                sum += int32_t(a[i * k + q]) * int32_t(bt[j * k + q]);
            c[i * n + j] = sum;
          }
    return c;
}
#ifdef MF_AVX2
static inline int32_t dot_decoded_avx2(
    const std::vector<int8_t>& a, size_t ao,
    const std::vector<int8_t>& b, size_t bo, size_t k) {
    const __m256i ones = _mm256_set1_epi16(1);
    int64_t sum = 0;
    size_t q = 0;
    for (; q + 16 <= k; q += 16) {
        const __m128i av = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a.data() + ao + q));
        const __m128i bv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b.data() + bo + q));
        const __m256i aw = _mm256_cvtepi8_epi16(av);
        const __m256i bw = _mm256_cvtepi8_epi16(bv);
        const __m256i prod = _mm256_mullo_epi16(aw, bw);
        const __m256i pairs = _mm256_madd_epi16(prod, ones);
        alignas(32) int32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), pairs);
        for (int32_t v : lanes) sum += v;
    }
    for (; q < k; ++q) sum += int32_t(a[ao + q]) * int32_t(b[bo + q]);
    return static_cast<int32_t>(sum);
}
static std::vector<int32_t> gemm_decoded_avx2(
    const std::vector<int8_t>& a, const std::vector<int8_t>& bt,
    size_t m, size_t n, size_t k, size_t tile) {
    std::vector<int32_t> c(m * n, 0);
    for (size_t ii = 0; ii < m; ii += tile)
      for (size_t jj = 0; jj < n; jj += tile)
        for (size_t i = ii; i < std::min(ii + tile, m); ++i)
          for (size_t j = jj; j < std::min(jj + tile, n); ++j)
            c[i * n + j] = dot_decoded_avx2(a, i * k, bt, j * k, k);
    return c;
}
#endif
static volatile int32_t sink = 0;
template<class F> static double median_ms(F fn, int reps) {
    std::vector<double> times;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto result = fn();
        sink = result.empty() ? 0 : (result.front() ^ result.back());
        const auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}
int main(int argc, char** argv) {
    const size_t m = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 128;
    const size_t n = m, k = m, tile = 4;
    const int reps = argc > 2 ? std::max(3, std::atoi(argv[2])) : 5;
    if (m == 0 || m % 2 || k < 32 || k % 16 != 0) {
        std::cerr << "M must be positive/even; K=M must be >=32 and divisible by 16\n";
        return 2;
    }
    const auto ap = make_data(m * k, 333), bp = make_data(n * k, 444);
    const auto reference = gemm_packed_ref(ap, bp, m, n, k, tile);
    const auto da = unpack(ap, m * k), db = unpack(bp, n * k);
    const auto decoded = gemm_decoded_scalar(da, db, m, n, k, tile);
    if (decoded != reference) { std::cerr << "decoded scalar mismatch\n"; return 3; }
    const double packed_ms = median_ms([&] { return gemm_packed_ref(ap, bp, m, n, k, tile); }, reps);
    const double decode_ms = median_ms([&] { auto x = unpack(ap, m*k); auto y = unpack(bp, n*k); sink = int32_t(x[0]) + int32_t(y[0]); return std::vector<int32_t>{sink}; }, reps);
    const double decoded_scalar_ms = median_ms([&] { return gemm_decoded_scalar(da, db, m, n, k, tile); }, reps);
    std::cout << "engine=packed_reference shape=" << m << "x" << k << "x" << n << " median_ms=" << packed_ms << "\n";
    std::cout << "engine=unpack_once median_ms=" << decode_ms << "\n";
    std::cout << "engine=decoded_scalar_gemm median_ms=" << decoded_scalar_ms
              << " decode_plus_gemm_ms=" << decode_ms + decoded_scalar_ms << "\n";
#ifdef MF_AVX2
    const auto actual = gemm_decoded_avx2(da, db, m, n, k, tile);
    if (actual != reference) { std::cerr << "decoded AVX2 mismatch\n"; return 4; }
    const double avx_ms = median_ms([&] { return gemm_decoded_avx2(da, db, m, n, k, tile); }, reps);
    std::cout << "engine=decoded_avx2_gemm median_ms=" << avx_ms
              << " decode_plus_gemm_ms=" << decode_ms + avx_ms
              << " packed_reference_speedup=" << packed_ms / (decode_ms + avx_ms) << "\n";
#else
    std::cout << "engine=decoded_avx2_gemm status=not_built\n";
#endif
    std::cout << "correctness=PASS outputs=" << reference.size() << "\n";
    return 0;
}
