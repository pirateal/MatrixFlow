#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "matrixflow_bitplane_alu.hpp"

namespace mf_fp4_bridge {
using Clock = std::chrono::steady_clock;
constexpr std::size_t kLanes = 64;
constexpr std::uint8_t kMask = 0x0f;

// Four 64-bit wire planes represent 64 independent unsigned FP4 values.
// 32 bytes is the same raw payload size as 64 packed nibbles.
struct alignas(32) Fp4PlaneWord { std::uint64_t bit[4]{}; };
static_assert(sizeof(Fp4PlaneWord) == 32);

struct PackedResults {
    std::vector<std::uint8_t> z16;
    std::vector<std::uint8_t> gf2;
};

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error("FAIL: " + message);
}

std::uint8_t get_nibble(const std::vector<std::uint8_t>& packed, std::size_t i) {
    if (i / 2 >= packed.size()) throw std::out_of_range("FP4 nibble index outside packed buffer");
    const auto byte = packed[i / 2];
    return (i & 1U) ? static_cast<std::uint8_t>(byte >> 4)
                    : static_cast<std::uint8_t>(byte & kMask);
}

void set_nibble(std::vector<std::uint8_t>& packed, std::size_t i, std::uint8_t value) {
    if (value > kMask) throw std::invalid_argument("FP4 value must be in range 0..15");
    if (i / 2 >= packed.size()) throw std::out_of_range("FP4 nibble index outside packed buffer");
    if (i & 1U) packed[i / 2] = static_cast<std::uint8_t>((packed[i / 2] & 0x0fU) | (value << 4));
    else packed[i / 2] = static_cast<std::uint8_t>((packed[i / 2] & 0xf0U) | value);
}

std::vector<std::uint8_t> pack_fp4(const std::vector<std::uint8_t>& values) {
    std::vector<std::uint8_t> packed((values.size() + 1) / 2, 0);
    for (std::size_t i = 0; i < values.size(); ++i) set_nibble(packed, i, values[i]);
    return packed;
}

std::vector<std::uint8_t> unpack_fp4(const std::vector<std::uint8_t>& packed, std::size_t count) {
    if (packed.size() != (count + 1) / 2) throw std::invalid_argument("packed length/count mismatch");
    std::vector<std::uint8_t> values(count);
    for (std::size_t i = 0; i < count; ++i) values[i] = get_nibble(packed, i);
    return values;
}

Fp4PlaneWord encode_planes(const std::array<std::uint8_t, kLanes>& values) {
    Fp4PlaneWord word{};
    for (std::size_t lane = 0; lane < kLanes; ++lane) {
        if (values[lane] > kMask) throw std::invalid_argument("plane input is not FP4");
        const auto lane_mask = std::uint64_t{1} << lane;
        for (unsigned bit = 0; bit < 4; ++bit)
            if ((values[lane] >> bit) & 1U) word.bit[bit] |= lane_mask;
    }
    return word;
}

std::array<std::uint8_t, kLanes> decode_planes(const Fp4PlaneWord& word) {
    std::array<std::uint8_t, kLanes> values{};
    for (std::size_t lane = 0; lane < kLanes; ++lane)
        for (unsigned bit = 0; bit < 4; ++bit)
            values[lane] |= static_cast<std::uint8_t>(((word.bit[bit] >> lane) & 1ULL) << bit);
    return values;
}

Fp4PlaneWord z16_add(const Fp4PlaneWord& a, const Fp4PlaneWord& b) {
    Fp4PlaneWord result{};
    mf_bitplane::z16_add(a.bit, b.bit, result.bit);
    return result;
}

Fp4PlaneWord gf2_xor(const Fp4PlaneWord& a, const Fp4PlaneWord& b) {
    Fp4PlaneWord result{};
    mf_bitplane::gf2_xor(a.bit, b.bit, result.bit);
    return result;
}

// End-to-end path: packed FP4 -> 64-lane wire planes -> common ALU -> packed FP4.
PackedResults execute_matrixflow(const std::vector<std::uint8_t>& pa,
                                 const std::vector<std::uint8_t>& pb, std::size_t count) {
    const std::size_t bytes = (count + 1) / 2;
    if (pa.size() != bytes || pb.size() != bytes) throw std::invalid_argument("input packed size mismatch");
    PackedResults out{std::vector<std::uint8_t>(bytes, 0), std::vector<std::uint8_t>(bytes, 0)};
    std::array<std::uint8_t, kLanes> a{}, b{};
    for (std::size_t base = 0; base < count; base += kLanes) {
        const auto active = std::min(kLanes, count - base);
        a.fill(0); b.fill(0);
        for (std::size_t lane = 0; lane < active; ++lane) {
            a[lane] = get_nibble(pa, base + lane);
            b[lane] = get_nibble(pb, base + lane);
        }
        const auto ap = encode_planes(a);
        const auto bp = encode_planes(b);
        const auto z = decode_planes(z16_add(ap, bp));
        const auto x = decode_planes(gf2_xor(ap, bp));
        for (std::size_t lane = 0; lane < active; ++lane) {
            set_nibble(out.z16, base + lane, z[lane]);
            set_nibble(out.gf2, base + lane, x[lane]);
        }
    }
    return out;
}

// Scalar reference consumes and produces the same packed interface.
PackedResults execute_scalar(const std::vector<std::uint8_t>& pa,
                             const std::vector<std::uint8_t>& pb, std::size_t count) {
    const std::size_t bytes = (count + 1) / 2;
    if (pa.size() != bytes || pb.size() != bytes) throw std::invalid_argument("scalar packed size mismatch");
    PackedResults out{std::vector<std::uint8_t>(bytes, 0), std::vector<std::uint8_t>(bytes, 0)};
    for (std::size_t i = 0; i < count; ++i) {
        const auto a = get_nibble(pa, i), b = get_nibble(pb, i);
        set_nibble(out.z16, i, static_cast<std::uint8_t>((a + b) & kMask));
        set_nibble(out.gf2, i, static_cast<std::uint8_t>(a ^ b));
    }
    return out;
}

std::uint64_t checksum(const std::vector<std::uint8_t>& bytes) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (auto value : bytes) { hash ^= value; hash *= 1099511628211ULL; }
    return hash;
}

void verify_equal(const PackedResults& actual, const PackedResults& expected) {
    require(actual.z16 == expected.z16, "Z16 output differs from scalar reference");
    require(actual.gf2 == expected.gf2, "GF(2) output differs from scalar reference");
}

void self_test() {
    std::vector<std::uint8_t> codec(257);
    for (std::size_t i = 0; i < codec.size(); ++i) codec[i] = static_cast<std::uint8_t>(i & kMask);
    require(unpack_fp4(pack_fp4(codec), codec.size()) == codec, "FP4 codec round-trip and odd tail");

    // Exhaustively cover all 16x16 operand pairs, in four complete 64-lane blocks.
    for (unsigned base = 0; base < 256; base += 64) {
        std::array<std::uint8_t, kLanes> a{}, b{};
        for (unsigned lane = 0; lane < 64; ++lane) {
            const unsigned index = base + lane;
            a[lane] = static_cast<std::uint8_t>(index / 16);
            b[lane] = static_cast<std::uint8_t>(index % 16);
        }
        const auto ap = encode_planes(a), bp = encode_planes(b);
        const auto z = decode_planes(z16_add(ap, bp));
        const auto x = decode_planes(gf2_xor(ap, bp));
        for (unsigned lane = 0; lane < 64; ++lane) {
            require(z[lane] == static_cast<std::uint8_t>((a[lane] + b[lane]) & kMask), "exhaustive Z16");
            require(x[lane] == static_cast<std::uint8_t>(a[lane] ^ b[lane]), "exhaustive GF(2)");
        }
    }

    constexpr std::size_t count = 65539; // deliberately odd, crosses many 64-lane words
    std::mt19937 rng(0x4d465046U);
    std::uniform_int_distribution<unsigned> dist(0, 15);
    std::vector<std::uint8_t> a(count), b(count);
    for (std::size_t i = 0; i < count; ++i) { a[i] = dist(rng); b[i] = dist(rng); }
    const auto pa = pack_fp4(a), pb = pack_fp4(b);
    const auto bitplanes = execute_matrixflow(pa, pb, count);
    const auto scalar = execute_scalar(pa, pb, count);
    verify_equal(bitplanes, scalar);
    require(unpack_fp4(bitplanes.z16, count).size() == count, "Z16 reconstruction count");
    require(unpack_fp4(bitplanes.gf2, count).size() == count, "GF(2) reconstruction count");

    bool rejected = false;
    try { (void)pack_fp4({0, 1, 16}); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "reject out-of-range FP4 values");
    std::cout << "PASS: FP4 pack/unpack, all values and odd-length tail\n";
    std::cout << "PASS: exhaustive 16x16 Z16 and GF(2) truth tables\n";
    std::cout << "PASS: 65,539 packed values through shared 64-lane circuit ALU and exact reconstruction\n";
    std::cout << "PASS: invalid FP4 values rejected\n";
}

void benchmark_quick(const std::string& output_path) {
    constexpr std::size_t count = 65536;
    std::mt19937 rng(0x4d465042U);
    std::uniform_int_distribution<unsigned> dist(0, 15);
    std::vector<std::uint8_t> a(count), b(count);
    for (std::size_t i = 0; i < count; ++i) { a[i] = dist(rng); b[i] = dist(rng); }
    const auto pa = pack_fp4(a), pb = pack_fp4(b);
    const auto t0 = Clock::now();
    const auto matrix = execute_matrixflow(pa, pb, count);
    const auto t1 = Clock::now();
    const auto scalar = execute_scalar(pa, pb, count);
    const auto t2 = Clock::now();
    verify_equal(matrix, scalar);
    const double matrix_s = std::chrono::duration<double>(t1 - t0).count();
    const double scalar_s = std::chrono::duration<double>(t2 - t1).count();
    const double matrix_rate = static_cast<double>(count) / matrix_s;
    const double scalar_rate = static_cast<double>(count) / scalar_s;
    std::ofstream report(output_path);
    if (!report) throw std::runtime_error("cannot write report: " + output_path);
    report << std::fixed << std::setprecision(6)
           << "{\n  \"schema\": \"matrixflow.fp4-circuit-bridge.v1\",\n"
           << "  \"nodes\": " << count << ",\n"
           << "  \"packed_input_bytes_each\": " << pa.size() << ",\n"
           << "  \"matrixflow_seconds\": " << matrix_s << ",\n"
           << "  \"scalar_reference_seconds\": " << scalar_s << ",\n"
           << "  \"matrixflow_nodes_per_second\": " << matrix_rate << ",\n"
           << "  \"scalar_nodes_per_second\": " << scalar_rate << ",\n"
           << "  \"z16_checksum\": " << checksum(matrix.z16) << ",\n"
           << "  \"gf2_checksum\": " << checksum(matrix.gf2) << ",\n"
           << "  \"exact\": true,\n"
           << "  \"note\": \"CPU software bit-plane bridge; not physical gate throughput or proof of cache residency.\"\n}\n";
    std::cout << "nodes=" << count << " matrixflow_nodes_per_second=" << std::fixed << std::setprecision(0)
              << matrix_rate << " scalar_nodes_per_second=" << scalar_rate << " exact=true\n";
    std::cout << "Report written to " << output_path << "\n";
}
} // namespace mf_fp4_bridge

int main(int argc, char** argv) {
    try {
        bool quick = false;
        std::string output = "fp4-circuit-bridge-quick.json";
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--self-test") mf_fp4_bridge::self_test();
            else if (arg == "--quick") quick = true;
            else if (arg == "--output" && i + 1 < argc) output = argv[++i];
            else if (arg == "--help") {
                std::cout << "Usage: matrixflow_fp4_circuit_bridge [--self-test] [--quick] [--output FILE]\n";
                return 0;
            } else throw std::invalid_argument("unknown argument: " + arg);
        }
        if (quick) mf_fp4_bridge::benchmark_quick(output);
        if (argc == 1) mf_fp4_bridge::self_test();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
