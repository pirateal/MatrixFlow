// MF-01: compact C++17 FP4 circuit-fabric microbenchmark.
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>

namespace {
constexpr std::size_t kNodes = 64;
constexpr std::uint8_t kMask = 0x0F;
using Table = std::array<std::uint8_t, 256>;
using PackedTable = std::array<std::uint8_t, 128>;

inline std::uint8_t formula(std::uint8_t a, std::uint8_t b, std::size_t node) {
    return static_cast<std::uint8_t>(((a * 3u) ^ (b * 5u) ^ (node * 7u)) & kMask);
}
std::array<Table, kNodes> make_tables() {
    std::array<Table, kNodes> tables{};
    for (std::size_t n = 0; n < kNodes; ++n)
        for (unsigned a = 0; a < 16; ++a)
            for (unsigned b = 0; b < 16; ++b)
                tables[n][(a << 4u) | b] = formula(a, b, n);
    return tables;
}
std::array<PackedTable, kNodes> pack_tables(const std::array<Table, kNodes>& tables) {
    std::array<PackedTable, kNodes> packed{};
    for (std::size_t n = 0; n < kNodes; ++n)
        for (std::size_t i = 0; i < 256; ++i)
            packed[n][i >> 1u] |= static_cast<std::uint8_t>(
                (tables[n][i] & kMask) << ((i & 1u) * 4u));
    return packed;
}
struct Inputs {
    std::array<std::uint8_t, kNodes> a{}, b{};
};
std::array<std::uint8_t, kNodes> run_formula(const Inputs& in) {
    std::array<std::uint8_t, kNodes> out{};
    for (std::size_t n = 0; n < kNodes; ++n) out[n] = formula(in.a[n], in.b[n], n);
    return out;
}
std::array<std::uint8_t, kNodes> run_lut(const std::array<Table, kNodes>& t, const Inputs& in) {
    std::array<std::uint8_t, kNodes> out{};
    for (std::size_t n = 0; n < kNodes; ++n) out[n] = t[n][(in.a[n] << 4u) | in.b[n]];
    return out;
}
std::array<std::uint8_t, kNodes> run_packed(const std::array<PackedTable, kNodes>& t, const Inputs& in) {
    std::array<std::uint8_t, kNodes> out{};
    for (std::size_t n = 0; n < kNodes; ++n) {
        const unsigned index = (in.a[n] << 4u) | in.b[n];
        const auto byte = t[n][index >> 1u];
        out[n] = static_cast<std::uint8_t>((byte >> ((index & 1u) * 4u)) & kMask);
    }
    return out;
}
template <typename Fn>
void bench(const std::string& name, Fn fn,
           const std::array<std::uint8_t, kNodes>& expected,
           double seconds, volatile std::uint64_t& sink) {
    using clock = std::chrono::steady_clock;
    std::uint64_t sweeps = 0;
    const auto start = clock::now();
    while (std::chrono::duration<double>(clock::now() - start).count() < seconds) {
        const auto out = fn();
        if (out != expected) { std::cerr << name << ": correctness failure\n"; std::exit(2); }
        sink += out[sweeps % kNodes];
        ++sweeps;
    }
    const double elapsed = std::chrono::duration<double>(clock::now() - start).count();
    std::cout << name << ": " << std::fixed << std::setprecision(0)
              << (sweeps * kNodes / elapsed) << " node-evals/s (" << sweeps
              << " sweeps; " << std::setprecision(3) << elapsed << " s)\n";
}
} // namespace

int main(int argc, char** argv) {
    const double seconds = argc > 1 ? std::stod(argv[1]) : 0.20;
    const auto tables = make_tables();
    const auto packed = pack_tables(tables);
    Inputs in{};
    std::mt19937 rng(0x4D463031u);
    for (std::size_t n = 0; n < kNodes; ++n) {
        in.a[n] = static_cast<std::uint8_t>(rng() & kMask);
        in.b[n] = static_cast<std::uint8_t>(rng() & kMask);
    }
    const auto expected = run_formula(in);
    if (run_lut(tables, in) != expected || run_packed(packed, in) != expected) {
        std::cerr << "MF-01 correctness: FAIL\n"; return 2;
    }
    std::cout << "MF-01 correctness: PASS\n"
              << "nodes=64; FP4 domain=16; table=256 entries/node; packed=128 bytes/node\n";
    volatile std::uint64_t sink = 0;
    bench("specialized", [&] { return run_formula(in); }, expected, seconds, sink);
    bench("byte_lut", [&] { return run_lut(tables, in); }, expected, seconds, sink);
    bench("packed_nibble_lut", [&] { return run_packed(packed, in); }, expected, seconds, sink);
    return sink == 0xFFFFFFFFFFFFFFFFull ? 1 : 0;
}
