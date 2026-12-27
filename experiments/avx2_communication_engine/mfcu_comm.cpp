// MatrixFlow Communication Processing Unit (MFCU) - bounded CPU prototype.
// Exact, lossless INT4 packing plus scalar/AVX2 XOR and four-shard parity.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

using Clock = std::chrono::steady_clock;

static std::vector<uint8_t> pack_i4(const std::vector<int8_t>& in) {
    std::vector<uint8_t> out((in.size() + 1) / 2, 0);
    for (size_t i = 0; i < in.size(); ++i) {
        const uint8_t nib = static_cast<uint8_t>(in[i]) & 0x0f;
        if ((i & 1) == 0) out[i / 2] = nib;
        else out[i / 2] |= static_cast<uint8_t>(nib << 4);
    }
    return out;
}
static std::vector<int8_t> unpack_i4(const std::vector<uint8_t>& in, size_t count) {
    std::vector<int8_t> out(count);
    for (size_t i = 0; i < count; ++i) {
        int8_t v = static_cast<int8_t>((in[i / 2] >> ((i & 1) * 4)) & 0x0f);
        out[i] = (v & 8) ? static_cast<int8_t>(v - 16) : v;
    }
    return out;
}
static void xor_scalar(uint8_t* dst, const uint8_t* a, const uint8_t* b, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = a[i] ^ b[i];
}
static void parity4_scalar(uint8_t* dst, const uint8_t* a, const uint8_t* b,
                           const uint8_t* c, const uint8_t* d, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = a[i] ^ b[i] ^ c[i] ^ d[i];
}
#if defined(__AVX2__)
static void xor_avx2(uint8_t* dst, const uint8_t* a, const uint8_t* b, size_t n) {
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(x, y));
    }
    for (; i < n; ++i) dst[i] = a[i] ^ b[i];
}
static void parity4_avx2(uint8_t* dst, const uint8_t* a, const uint8_t* b,
                         const uint8_t* c, const uint8_t* d, size_t n) {
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        __m256i z = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + i));
        __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
            _mm256_xor_si256(_mm256_xor_si256(x, y), _mm256_xor_si256(z, w)));
    }
    for (; i < n; ++i) dst[i] = a[i] ^ b[i] ^ c[i] ^ d[i];
}
#endif

template<class Fn> static double bench(Fn fn, int rounds) {
    auto t0 = Clock::now();
    for (int i = 0; i < rounds; ++i) fn();
    auto t1 = Clock::now();
    return std::chrono::duration<double>(t1 - t0).count() / rounds;
}
static uint64_t checksum(const std::vector<uint8_t>& v) {
    uint64_t s = 0; for (size_t i = 0; i < v.size(); ++i) s = (s * 131) ^ v[i]; return s;
}
int main() {
    constexpr size_t N = 8u * 1024u * 1024u;
    constexpr int ROUNDS = 12;
    std::mt19937 rng(0x4d465055);
    std::uniform_int_distribution<int> byte_dist(0, 255), i4_dist(-8, 7);
    std::vector<int8_t> q(N);
    for (auto& x : q) x = static_cast<int8_t>(i4_dist(rng));
    auto packed = pack_i4(q);
    auto restored = unpack_i4(packed, q.size());
    if (restored != q) { std::cerr << "INT4 round-trip FAIL\n"; return 1; }

    std::vector<uint8_t> a(N), b(N), c(N), d(N), ref(N), out(N), p_ref(N), p_out(N);
    for (auto* v : {&a, &b, &c, &d}) for (auto& x : *v) x = static_cast<uint8_t>(byte_dist(rng));
    xor_scalar(ref.data(), a.data(), b.data(), N);
    parity4_scalar(p_ref.data(), a.data(), b.data(), c.data(), d.data(), N);
    const double scalar_xor = bench([&]{ xor_scalar(out.data(), a.data(), b.data(), N); }, ROUNDS);
    const double scalar_parity = bench([&]{ parity4_scalar(p_out.data(), a.data(), b.data(), c.data(), d.data(), N); }, ROUNDS);
    if (out != ref || p_out != p_ref) { std::cerr << "scalar correctness FAIL\n"; return 2; }
    std::cout << "INT4 round-trip=PASS values=" << q.size() << " packed_bytes=" << packed.size() << "\n";
    std::cout << "scalar xor_MB_s=" << (N / 1e6 / scalar_xor)
              << " parity_MB_s=" << (N / 1e6 / scalar_parity) << "\n";
#if defined(__AVX2__)
    const double avx_xor = bench([&]{ xor_avx2(out.data(), a.data(), b.data(), N); }, ROUNDS);
    const double avx_parity = bench([&]{ parity4_avx2(p_out.data(), a.data(), b.data(), c.data(), d.data(), N); }, ROUNDS);
    if (out != ref || p_out != p_ref) { std::cerr << "AVX2 correctness FAIL\n"; return 3; }
    std::cout << "AVX2 xor_MB_s=" << (N / 1e6 / avx_xor)
              << " parity_MB_s=" << (N / 1e6 / avx_parity)
              << " xor_speedup=" << (scalar_xor / avx_xor)
              << " parity_speedup=" << (scalar_parity / avx_parity) << "\n";
#else
    std::cout << "AVX2=not_compiled (portable fallback)\n";
#endif
    std::cout << "checksum=" << checksum(out) << " parity_checksum=" << checksum(p_out) << "\n";
    return 0;
}
