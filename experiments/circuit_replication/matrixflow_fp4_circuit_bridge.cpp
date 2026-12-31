// Reproducibility rerun: preserve the existing FP4 packed-vs-plane-resident benchmark
// unchanged so the quick CI profile can remeasure both paths on a fresh hosted runner.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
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
constexpr std::size_t kTileRows = 8;
constexpr std::size_t kTileCols = 8;
constexpr std::uint8_t kMask = 0x0f;
static_assert(kTileRows * kTileCols == kLanes);
constexpr std::size_t tile_lane(std::size_t row, std::size_t col) {
    return row * kTileCols + col; // row-major mapping of an 8x8 MatrixFlow tile
}

// Four 64-bit wire planes represent one row-major 8x8 tile of unsigned FP4 nodes.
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

void set_plane_lane(Fp4PlaneWord& word, std::size_t lane, std::uint8_t value) {
    if (lane >= kLanes || value > kMask) throw std::invalid_argument("invalid FP4 plane lane");
    const auto mask = std::uint64_t{1} << lane;
    for (unsigned bit = 0; bit < 4; ++bit)
        if ((value >> bit) & 1U) word.bit[bit] |= mask;
}

constexpr auto make_packed_byte_plane_lut() {
    std::array<std::array<std::uint8_t, 256>, 4> lut{};
    for (unsigned packed = 0; packed < 256; ++packed) {
        const auto lo = static_cast<std::uint8_t>(packed & 0x0fU);
        const auto hi = static_cast<std::uint8_t>(packed >> 4);
        for (unsigned bit = 0; bit < 4; ++bit) {
            if ((lo >> bit) & 1U) lut[bit][packed] |= 0x01U;
            if ((hi >> bit) & 1U) lut[bit][packed] |= 0x02U;
        }
    }
    return lut;
}
constexpr auto kPackedBytePlaneLut = make_packed_byte_plane_lut();

// Transpose packed bytes (two FP4 nodes each) into four lane planes using a
// small byte lookup table. The final odd node is handled without over-reading.
Fp4PlaneWord encode_packed_tile(const std::vector<std::uint8_t>& packed,
                                std::size_t base, std::size_t active) {
    if (active > kLanes || (base & 1U) != 0)
        throw std::invalid_argument("invalid packed FP4 tile bounds");
    Fp4PlaneWord word{};
    const auto pair_count = active / 2;
    const auto byte_base = base / 2;
    for (std::size_t byte_index = 0; byte_index < pair_count; ++byte_index) {
        const auto value = packed[byte_base + byte_index];
        const auto shift = static_cast<unsigned>(byte_index * 2);
        for (unsigned bit = 0; bit < 4; ++bit)
            word.bit[bit] |= static_cast<std::uint64_t>(kPackedBytePlaneLut[bit][value]) << shift;
    }
    if ((active & 1U) != 0)
        set_plane_lane(word, active - 1, get_nibble(packed, base + active - 1));
    return word;
}

// Re-interleave adjacent lanes directly into packed output bytes.
void pack_plane_tile(const Fp4PlaneWord& word, std::vector<std::uint8_t>& output,
                     std::size_t base, std::size_t active) {
    const auto pair_count = active / 2;
    const auto byte_base = base / 2;
    for (std::size_t pair = 0; pair < pair_count; ++pair) {
        const auto lane = pair * 2;
        std::uint8_t packed = 0;
        for (unsigned bit = 0; bit < 4; ++bit) {
            packed |= static_cast<std::uint8_t>(((word.bit[bit] >> lane) & 1ULL) << bit);
            packed |= static_cast<std::uint8_t>(((word.bit[bit] >> (lane + 1)) & 1ULL) << (bit + 4));
        }
        output[byte_base + pair] = packed;
    }
    if ((active & 1U) != 0) {
        std::uint8_t value = 0;
        const auto lane = active - 1;
        for (unsigned bit = 0; bit < 4; ++bit)
            value |= static_cast<std::uint8_t>(((word.bit[bit] >> lane) & 1ULL) << bit);
        set_nibble(output, base + lane, value);
    }
}

// Encode a packed FP4 tensor once and retain its native 8x8 plane tiles.
std::vector<Fp4PlaneWord> encode_packed_tiles(const std::vector<std::uint8_t>& packed,
                                               std::size_t count) {
    if (packed.size() != (count + 1) / 2)
        throw std::invalid_argument("packed tensor size/count mismatch");
    std::vector<Fp4PlaneWord> tiles;
    tiles.reserve((count + kLanes - 1) / kLanes);
    for (std::size_t base = 0; base < count; base += kLanes)
        tiles.push_back(encode_packed_tile(packed, base, std::min(kLanes, count - base)));
    return tiles;
}

// Execute from MatrixFlow-native plane-resident tensors. Inputs are prepared
// outside the timed kernel; only the final output crosses back to packed FP4.
std::vector<std::uint8_t> execute_matrixflow_chain_planes(
    const std::vector<Fp4PlaneWord>& a, const std::vector<Fp4PlaneWord>& b,
    const std::vector<Fp4PlaneWord>& c, const std::vector<Fp4PlaneWord>& d,
    std::size_t count) {
    const auto tile_count = (count + kLanes - 1) / kLanes;
    if (a.size() != tile_count || b.size() != tile_count ||
        c.size() != tile_count || d.size() != tile_count)
        throw std::invalid_argument("plane-resident chain tile count mismatch");
    std::vector<std::uint8_t> output((count + 1) / 2, 0);
    for (std::size_t tile = 0; tile < tile_count; ++tile) {
        const auto base = tile * kLanes;
        const auto active = std::min(kLanes, count - base);
        const auto t0 = z16_add(a[tile], b[tile]);
        const auto t1 = gf2_xor(t0, c[tile]);
        const auto y = z16_add(t1, d[tile]);
        pack_plane_tile(y, output, base, active);
    }
    return output;
}

// Keep all intermediate values in the 8x8 bit-plane tile. Only the final result
// is reconstructed to packed FP4. Operation chain:
// T0 = (A + B) mod 16; T1 = T0 XOR C; Y = (T1 + D) mod 16.
std::vector<std::uint8_t> execute_matrixflow_chain(
    const std::vector<std::uint8_t>& pa, const std::vector<std::uint8_t>& pb,
    const std::vector<std::uint8_t>& pc, const std::vector<std::uint8_t>& pd,
    std::size_t count) {
    const std::size_t bytes = (count + 1) / 2;
    if (pa.size() != bytes || pb.size() != bytes || pc.size() != bytes || pd.size() != bytes)
        throw std::invalid_argument("persistent-chain packed input size mismatch");
    return execute_matrixflow_chain_planes(encode_packed_tiles(pa, count),
                                            encode_packed_tiles(pb, count),
                                            encode_packed_tiles(pc, count),
                                            encode_packed_tiles(pd, count), count);
}

std::vector<std::uint8_t> execute_scalar_chain(
    const std::vector<std::uint8_t>& pa, const std::vector<std::uint8_t>& pb,
    const std::vector<std::uint8_t>& pc, const std::vector<std::uint8_t>& pd,
    std::size_t count) {
    const std::size_t bytes = (count + 1) / 2;
    if (pa.size() != bytes || pb.size() != bytes || pc.size() != bytes || pd.size() != bytes)
        throw std::invalid_argument("scalar-chain packed input size mismatch");
    std::vector<std::uint8_t> output(bytes, 0);
    for (std::size_t i = 0; i < count; ++i) {
        const auto a = get_nibble(pa, i);
        const auto b = get_nibble(pb, i);
        const auto c = get_nibble(pc, i);
        const auto d = get_nibble(pd, i);
        const auto t0 = static_cast<std::uint8_t>((a + b) & kMask);
        const auto t1 = static_cast<std::uint8_t>(t0 ^ c);
        const auto y = static_cast<std::uint8_t>((t1 + d) & kMask);
        set_nibble(output, i, y);
    }
    return output;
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


    // Exhaust all 16^4 input combinations through the persistent three-op tile.
    constexpr std::size_t exhaustive_chain_count = 65536;
    std::vector<std::uint8_t> ca(exhaustive_chain_count), cb(exhaustive_chain_count);
    std::vector<std::uint8_t> cc(exhaustive_chain_count), cd(exhaustive_chain_count);
    for (std::size_t i = 0; i < exhaustive_chain_count; ++i) {
        ca[i] = static_cast<std::uint8_t>(i & 0x0fU);
        cb[i] = static_cast<std::uint8_t>((i >> 4) & 0x0fU);
        cc[i] = static_cast<std::uint8_t>((i >> 8) & 0x0fU);
        cd[i] = static_cast<std::uint8_t>((i >> 12) & 0x0fU);
    }
    const auto pca = pack_fp4(ca), pcb = pack_fp4(cb);
    const auto pcc = pack_fp4(cc), pcd = pack_fp4(cd);
    const auto chain_planes = execute_matrixflow_chain(pca, pcb, pcc, pcd, exhaustive_chain_count);
    const auto chain_scalar = execute_scalar_chain(pca, pcb, pcc, pcd, exhaustive_chain_count);
    const auto chain_native = execute_matrixflow_chain_planes(
        encode_packed_tiles(pca, exhaustive_chain_count),
        encode_packed_tiles(pcb, exhaustive_chain_count),
        encode_packed_tiles(pcc, exhaustive_chain_count),
        encode_packed_tiles(pcd, exhaustive_chain_count), exhaustive_chain_count);
    require(chain_planes == chain_scalar, "exhaustive 16^4 persistent operation chain");
    require(chain_native == chain_scalar, "exhaustive 16^4 plane-resident operation chain");

    // Exercise the chain through an odd-length packed tail as well.
    std::vector<std::uint8_t> c(count), d(count);
    for (std::size_t i = 0; i < count; ++i) { c[i] = dist(rng); d[i] = dist(rng); }
    const auto pc = pack_fp4(c), pd = pack_fp4(d);
    const auto persistent = execute_matrixflow_chain(pa, pb, pc, pd, count);
    const auto persistent_ref = execute_scalar_chain(pa, pb, pc, pd, count);
    const auto persistent_native = execute_matrixflow_chain_planes(
        encode_packed_tiles(pa, count), encode_packed_tiles(pb, count),
        encode_packed_tiles(pc, count), encode_packed_tiles(pd, count), count);
    require(persistent == persistent_ref, "65,539-node persistent operation chain");
    require(persistent_native == persistent_ref, "65,539-node plane-resident operation chain");
    require(unpack_fp4(persistent, count).size() == count, "persistent chain reconstruction count");
    require(tile_lane(7, 7) == 63 && tile_lane(0, 0) == 0,
            "row-major 8x8 tile coordinate mapping");
    std::cout << "PASS: exhaustive 16^4 three-operation persistent chain\n";
    std::cout << "PASS: 65,539-node 8x8-tiled persistent chain and odd tail reconstruction\n";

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
    std::vector<std::uint8_t> a(count), b(count), c(count), d(count);
    for (std::size_t i = 0; i < count; ++i) {
        a[i] = dist(rng); b[i] = dist(rng); c[i] = dist(rng); d[i] = dist(rng);
    }
    const auto pa = pack_fp4(a), pb = pack_fp4(b), pc = pack_fp4(c), pd = pack_fp4(d);

    // Preserve the original single-operation bridge baseline.
    const auto pair_matrix_start = Clock::now();
    const auto pair_matrix = execute_matrixflow(pa, pb, count);
    const auto pair_matrix_stop = Clock::now();
    const auto pair_scalar = execute_scalar(pa, pb, count);
    const auto pair_scalar_stop = Clock::now();
    verify_equal(pair_matrix, pair_scalar);
    const double pair_matrix_s = std::chrono::duration<double>(pair_matrix_stop - pair_matrix_start).count();
    const double pair_scalar_s = std::chrono::duration<double>(pair_scalar_stop - pair_matrix_stop).count();

    // Pre-encode a MatrixFlow-native residency set once. Measure this setup
    // separately so repeated-use break-even can be calculated explicitly.
    const auto input_encode_start = Clock::now();
    const auto plane_a = encode_packed_tiles(pa, count);
    const auto plane_b = encode_packed_tiles(pb, count);
    const auto plane_c = encode_packed_tiles(pc, count);
    const auto plane_d = encode_packed_tiles(pd, count);
    const auto input_encode_stop = Clock::now();
    const double input_plane_encode_s =
        std::chrono::duration<double>(input_encode_stop - input_encode_start).count();

    const auto warm_matrix = execute_matrixflow_chain(pa, pb, pc, pd, count);
    const auto warm_native = execute_matrixflow_chain_planes(plane_a, plane_b, plane_c, plane_d, count);
    const auto warm_scalar = execute_scalar_chain(pa, pb, pc, pd, count);
    require(warm_matrix == warm_scalar && warm_native == warm_scalar,
            "persistent chain warm-up exactness");
    std::vector<double> plane_times, resident_plane_times, scalar_times;
    for (unsigned repeat = 0; repeat < 5; ++repeat) {
        auto run_e2e = [&]() {
            const auto t0 = Clock::now();
            const auto result = execute_matrixflow_chain(pa, pb, pc, pd, count);
            const auto t1 = Clock::now();
            require(result == warm_scalar, "end-to-end plane chain timed sample exactness");
            plane_times.push_back(std::chrono::duration<double>(t1 - t0).count());
        };
        auto run_scalar = [&]() {
            const auto t0 = Clock::now();
            const auto result = execute_scalar_chain(pa, pb, pc, pd, count);
            const auto t1 = Clock::now();
            require(result == warm_scalar, "scalar chain timed sample exactness");
            scalar_times.push_back(std::chrono::duration<double>(t1 - t0).count());
        };
        auto run_resident = [&]() {
            const auto t0 = Clock::now();
            const auto result = execute_matrixflow_chain_planes(plane_a, plane_b, plane_c, plane_d, count);
            const auto t1 = Clock::now();
            require(result == warm_scalar, "plane-resident chain timed sample exactness");
            resident_plane_times.push_back(std::chrono::duration<double>(t1 - t0).count());
        };
        if ((repeat & 1U) == 0) { run_e2e(); run_scalar(); run_resident(); }
        else { run_scalar(); run_resident(); run_e2e(); }
    }
    const auto median = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };
    const double chain_matrix_s = median(plane_times);
    const double chain_resident_s = median(resident_plane_times);
    const double chain_scalar_s = median(scalar_times);
    const double pair_matrix_rate = static_cast<double>(count) / pair_matrix_s;
    const double pair_scalar_rate = static_cast<double>(count) / pair_scalar_s;
    const double chain_matrix_rate = static_cast<double>(count) / chain_matrix_s;
    const double chain_resident_rate = static_cast<double>(count) / chain_resident_s;
    const double chain_scalar_rate = static_cast<double>(count) / chain_scalar_s;
    const double resident_savings_per_reuse = chain_scalar_s - chain_resident_s;
    const auto resident_break_even_reuses = resident_savings_per_reuse > 0.0
        ? static_cast<std::size_t>(std::ceil(input_plane_encode_s / resident_savings_per_reuse))
        : std::size_t{0};

    std::ofstream report(output_path);
    if (!report) throw std::runtime_error("cannot write report: " + output_path);
    report << std::fixed << std::setprecision(6)
           << "{\n  \"schema\": \"matrixflow.fp4-circuit-bridge.v2\",\n"
           << "  \"nodes\": " << count << ",\n"
           << "  \"tile_shape\": [8, 8],\n"
           << "  \"single_operation_bridge\": {\n"
           << "    \"matrixflow_seconds\": " << pair_matrix_s << ",\n"
           << "    \"scalar_reference_seconds\": " << pair_scalar_s << ",\n"
           << "    \"matrixflow_nodes_per_second\": " << pair_matrix_rate << ",\n"
           << "    \"scalar_nodes_per_second\": " << pair_scalar_rate << ",\n"
           << "    \"z16_checksum\": " << checksum(pair_matrix.z16) << ",\n"
           << "    \"gf2_checksum\": " << checksum(pair_matrix.gf2) << ",\n"
           << "    \"exact\": true\n"
           << "  },\n"
           << "  \"persistent_three_operation_chain\": {\n"
           << "    \"operations\": [\"Z16_ADD\", \"GF2_XOR\", \"Z16_ADD\"],\n"
           << "    \"plane_path_median_seconds\": " << chain_matrix_s << ",\n"
           << "    \"scalar_path_median_seconds\": " << chain_scalar_s << ",\n"
           << "    \"plane_nodes_per_second\": " << chain_matrix_rate << ",\n"
           << "    \"scalar_nodes_per_second\": " << chain_scalar_rate << ",\n"
           << "    \"plane_to_scalar_ratio\": " << (chain_scalar_s / chain_matrix_s) << ",\n"
           << "    \"plane_resident_median_seconds\": " << chain_resident_s << ",\n"
           << "    \"plane_resident_nodes_per_second\": " << chain_resident_rate << ",\n"
           << "    \"plane_resident_to_scalar_ratio\": " << (chain_scalar_s / chain_resident_s) << ",\n"
           << "    \"plane_input_encode_seconds\": " << input_plane_encode_s << ",\n"
           << "    \"plane_resident_break_even_reuses\": " << resident_break_even_reuses << ",\n"
           << "    \"output_checksum\": " << checksum(warm_matrix) << ",\n"
           << "    \"exact\": true\n"
           << "  },\n"
           << "  \"note\": \"CPU software bit-plane 8x8 tiles; all paths reconstruct and validate final packed outputs. Not physical gate throughput or proof of cache residency.\"\n}\n";
    std::cout << "single_op_plane_nodes_per_second=" << std::fixed << std::setprecision(0) << pair_matrix_rate
              << " scalar_nodes_per_second=" << pair_scalar_rate << " exact=true\n";
    std::cout << "persistent_chain_plane_nodes_per_second=" << chain_matrix_rate
              << " scalar_nodes_per_second=" << chain_scalar_rate
              << " plane_to_scalar_ratio=" << std::setprecision(3)
              << chain_scalar_s / chain_matrix_s << " exact=true\n";
    std::cout << "plane_resident_chain_nodes_per_second=" << chain_resident_rate
              << " scalar_nodes_per_second=" << chain_scalar_rate
              << " plane_resident_to_scalar_ratio=" << std::setprecision(3)
              << chain_scalar_s / chain_resident_s << " exact=true\n";
    std::cout << "plane_input_encode_microseconds=" << std::fixed << std::setprecision(1)
              << (input_plane_encode_s * 1.0e6)
              << " break_even_reuses=" << resident_break_even_reuses << "\n";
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
