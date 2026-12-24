// MatrixFlow Pass36: AVX2 bit-plane packing and SWAR bit-plane unpacking.
// Reuses the exact Pass35 four-bit transform and scalar reference conversion.
#define MATRIXFLOW_PASS35_LIBRARY_ONLY
#include "fp4_same_operation_cache_compare.cpp"

#include <cstring>

template<int Shift>
static inline uint32_t movemask_shift36(__m256i value) {
    return static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_slli_epi16(value, Shift)));
}

static void encode_avx2_36(const std::vector<uint8_t>& src, Planes35& dst) {
    for (auto& plane : dst.p) std::fill(plane.begin(), plane.end(), 0);
    size_t i = 0;
#if MF35_AVX2_COMPILED
    for (; i + 64 <= src.size(); i += 64) {
        const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.data() + i));
        const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.data() + i + 32));
        const size_t word = i >> 6;
        dst.p[0][word] = uint64_t(movemask_shift36<7>(lo)) | (uint64_t(movemask_shift36<7>(hi)) << 32);
        dst.p[1][word] = uint64_t(movemask_shift36<6>(lo)) | (uint64_t(movemask_shift36<6>(hi)) << 32);
        dst.p[2][word] = uint64_t(movemask_shift36<5>(lo)) | (uint64_t(movemask_shift36<5>(hi)) << 32);
        dst.p[3][word] = uint64_t(movemask_shift36<4>(lo)) | (uint64_t(movemask_shift36<4>(hi)) << 32);
    }
#endif
    // Correctly handle an incomplete final 64-node word.
    for (; i < src.size(); ++i) {
        const size_t word = i >> 6;
        const uint64_t mask = uint64_t(1) << (i & 63u);
        const uint8_t value = src[i] & 0x0fu;
        for (unsigned bit = 0; bit < 4; ++bit)
            if ((value >> bit) & 1u) dst.p[bit][word] |= mask;
    }
}

static inline uint64_t spread_eight_bits36(uint8_t value) {
    uint64_t x = value;
    x = (x | (x << 28)) & 0x0000000f0000000full;
    x = (x | (x << 14)) & 0x0003000300030003ull;
    x = (x | (x << 7)) & 0x0101010101010101ull;
    return x;
}

static void decode_swar36(const Planes35& src, std::vector<uint8_t>& dst) {
    size_t i = 0;
    for (; i + 8 <= dst.size(); i += 8) {
        const size_t word = i >> 6;
        const unsigned shift = static_cast<unsigned>(i & 63u);
        uint64_t packed = 0;
        for (unsigned bit = 0; bit < 4; ++bit) {
            const uint8_t chunk = static_cast<uint8_t>((src.p[bit][word] >> shift) & 0xffu);
            packed |= spread_eight_bits36(chunk) << bit;
        }
        std::memcpy(dst.data() + i, &packed, sizeof(packed));
    }
    for (; i < dst.size(); ++i) {
        const size_t word = i >> 6;
        const unsigned bit_index = static_cast<unsigned>(i & 63u);
        dst[i] = static_cast<uint8_t>(
            ((src.p[0][word] >> bit_index) & 1u) |
            (((src.p[1][word] >> bit_index) & 1u) << 1) |
            (((src.p[2][word] >> bit_index) & 1u) << 2) |
            (((src.p[3][word] >> bit_index) & 1u) << 3));
    }
}


static bool validate_tails36() {
    const std::array<size_t, 7> tail_sizes = {1, 7, 63, 64, 65, 127, 129};
    for (size_t case_index = 0; case_index < tail_sizes.size(); ++case_index) {
        const size_t nodes = tail_sizes[case_index];
        std::vector<uint8_t> input(nodes), scalar_out(nodes), swar_out(nodes);
        uint32_t seed = 0x9e3779b9u ^ static_cast<uint32_t>(nodes);
        for (size_t i = 0; i < nodes; ++i) {
            seed = seed * 1664525u + 1013904223u;
            input[i] = static_cast<uint8_t>((seed >> 28) & 15u);
        }
        Planes35 scalar_planes(nodes), vector_planes(nodes);
        encode35(input, scalar_planes);
        encode_avx2_36(input, vector_planes);
        if (scalar_planes.p != vector_planes.p) return false;
        run_bitsliced35(scalar_planes, 3);
        run_bitsliced35(vector_planes, 3);
        decode35(scalar_planes, scalar_out);
        decode_swar36(vector_planes, swar_out);
        if (scalar_out != swar_out) return false;
    }
    return true;
}

static double median36(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

struct Samples36 {
    std::vector<double> scalar_pack, avx2_pack, scalar_unpack, swar_unpack;
    std::vector<double> avx2_byte, scalar_convert_e2e, fast_convert_e2e;
};

static uint64_t hash36(const std::vector<uint8_t>& values) {
    uint64_t hash = 1469598103934665603ull;
    for (uint8_t v : values) { hash ^= v; hash *= 1099511628211ull; }
    return hash;
}

static bool benchmark36(size_t nodes, unsigned rounds, unsigned repeats) {
    std::vector<uint8_t> input(nodes), expected(nodes), byte_work(nodes), decoded(nodes);
    uint32_t seed = 0x4d463336u ^ static_cast<uint32_t>(nodes);
    for (size_t i = 0; i < nodes; ++i) {
        seed = seed * 1664525u + 1013904223u;
        input[i] = static_cast<uint8_t>((seed >> 28) & 15u);
    }
    expected = input;
    run_scalar35(expected, rounds);

    Planes35 scalar_planes(nodes), avx2_planes(nodes), work_planes(nodes), processed_planes(nodes);
    encode35(input, scalar_planes);
    encode_avx2_36(input, avx2_planes);
    if (scalar_planes.p != avx2_planes.p) {
        std::cerr << "ERROR pack_exactness_failed nodes=" << nodes << "\n";
        return false;
    }
    run_bitsliced35(avx2_planes, rounds);
    decode_swar36(avx2_planes, decoded);
    if (decoded != expected) {
        std::cerr << "ERROR swar_unpack_exactness_failed nodes=" << nodes << "\n";
        return false;
    }
    decode35(avx2_planes, decoded);
    if (decoded != expected) {
        std::cerr << "ERROR scalar_unpack_exactness_failed nodes=" << nodes << "\n";
        return false;
    }

    Samples36 samples;
    samples.scalar_pack.reserve(repeats); samples.avx2_pack.reserve(repeats);
    samples.scalar_unpack.reserve(repeats); samples.swar_unpack.reserve(repeats);
    samples.avx2_byte.reserve(repeats); samples.scalar_convert_e2e.reserve(repeats);
    samples.fast_convert_e2e.reserve(repeats);
    uint64_t sink = 0;

    auto sample_scalar_pack = [&]() {
        const auto begin = Clock35::now(); encode35(input, scalar_planes); const auto end = Clock35::now();
sink ^= scalar_planes.p[0][0];
        return std::chrono::duration<double, std::milli>(end - begin).count();
    };
    auto sample_avx2_pack = [&]() {
        const auto begin = Clock35::now(); encode_avx2_36(input, avx2_planes); const auto end = Clock35::now();
        sink ^= avx2_planes.p[1][0];
        return std::chrono::duration<double, std::milli>(end - begin).count();
    };
    processed_planes = scalar_planes;
    run_bitsliced35(processed_planes, rounds);
    auto sample_scalar_unpack = [&]() {
        const auto begin = Clock35::now(); decode35(processed_planes, decoded); const auto end = Clock35::now();
        if (decoded != expected) throw std::runtime_error("scalar unpack output mismatch");
        sink ^= hash36(decoded);
        return std::chrono::duration<double, std::milli>(end - begin).count();
    };
    auto sample_swar_unpack = [&]() {
        const auto begin = Clock35::now(); decode_swar36(processed_planes, decoded); const auto end = Clock35::now();
        if (decoded != expected) throw std::runtime_error("SWAR unpack output mismatch");
        sink ^= hash36(decoded);
        return std::chrono::duration<double, std::milli>(end - begin).count();
    };
    auto sample_avx2_byte = [&]() {
        byte_work = input;
        const auto begin = Clock35::now(); run_avx2_35(byte_work, rounds); const auto end = Clock35::now();
        if (byte_work != expected) throw std::runtime_error("AVX2 byte output mismatch");
        sink ^= hash36(byte_work);
        return std::chrono::duration<double, std::milli>(end - begin).count();
    };
    auto sample_scalar_e2e = [&]() {
        const auto begin = Clock35::now();
        encode35(input, work_planes); run_bitsliced35(work_planes, rounds); decode35(work_planes, decoded);
        const auto end = Clock35::now();
        if (decoded != expected) throw std::runtime_error("scalar-conversion end-to-end mismatch");
        sink ^= hash36(decoded);
        return std::chrono::duration<double, std::milli>(end - begin).count();
    };
    auto sample_fast_e2e = [&]() {
        const auto begin = Clock35::now();
        encode_avx2_36(input, work_planes); run_bitsliced35(work_planes, rounds); decode_swar36(work_planes, decoded);
        const auto end = Clock35::now();
        if (decoded != expected) throw std::runtime_error("fast-conversion end-to-end mismatch");
        sink ^= hash36(decoded);
        return std::chrono::duration<double, std::milli>(end - begin).count();
    };

    // Warm each path once before collecting interleaved samples.
    (void)sample_scalar_pack(); (void)sample_avx2_pack();
    (void)sample_scalar_unpack(); (void)sample_swar_unpack();
    (void)sample_avx2_byte(); (void)sample_scalar_e2e(); (void)sample_fast_e2e();

    for (unsigned repeat = 0; repeat < repeats; ++repeat) {
        for (unsigned offset = 0; offset < 7; ++offset) {
            const unsigned variant = (offset + repeat) % 7;
            double ms = 0.0;
            switch (variant) {
                case 0: ms = sample_scalar_pack(); samples.scalar_pack.push_back(ms); break;
                case 1: ms = sample_avx2_pack(); samples.avx2_pack.push_back(ms); break;
                case 2: ms = sample_scalar_unpack(); samples.scalar_unpack.push_back(ms); break;
                case 3: ms = sample_swar_unpack(); samples.swar_unpack.push_back(ms); break;
                case 4: ms = sample_avx2_byte(); samples.avx2_byte.push_back(ms); break;
                case 5: ms = sample_scalar_e2e(); samples.scalar_convert_e2e.push_back(ms); break;
                case 6: ms = sample_fast_e2e(); samples.fast_convert_e2e.push_back(ms); break;
            }
        }
    }

    const double sp = median36(samples.scalar_pack);
    const double ap = median36(samples.avx2_pack);
    const double su = median36(samples.scalar_unpack);
    const double fu = median36(samples.swar_unpack);
    const double ab = median36(samples.avx2_byte);
    const double se = median36(samples.scalar_convert_e2e);
    const double fe = median36(samples.fast_convert_e2e);
    const size_t packed_bytes = ((nodes + 63u) / 64u) * 32u;
    std::cout << "PASS36_RESULT nodes=" << nodes
              << " byte_state_bytes=" << nodes << " bitplane_state_bytes=" << packed_bytes
              << " rounds=" << rounds
              << " scalar_pack_ms=" << std::fixed << std::setprecision(4) << sp
              << " avx2_pack_ms=" << ap
              << " scalar_unpack_ms=" << su
              << " swar_unpack_ms=" << fu
              << " avx2_byte_ms=" << ab
              << " scalar_convert_e2e_ms=" << se
              << " fast_convert_e2e_ms=" << fe
              << " pack_speedup=" << std::setprecision(3) << (ap > 0 ? sp / ap : 0)
              << " unpack_speedup=" << (fu > 0 ? su / fu : 0)
              << " avx2_over_scalar_convert_e2e=" << (se > 0 ? ab / se : 0)
              << " avx2_over_fast_convert_e2e=" << (fe > 0 ? ab / fe : 0)
              << " exact_match=true checksum=" << hash36(expected) << " sink=" << sink << "\n";
    return true;
}

#ifndef MATRIXFLOW_PASS36_LIBRARY_ONLY
int main(int argc, char** argv) {
    unsigned rounds = 4, repeats = 3;
    bool smoke = false;
    size_t max_bytes = 64u * 1024u * 1024u;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--rounds" && i + 1 < argc) rounds = static_cast<unsigned>(std::strtoul(argv[++i], nullptr, 10));
        else if (arg == "--repeats" && i + 1 < argc) repeats = static_cast<unsigned>(std::strtoul(argv[++i], nullptr, 10));
        else if (arg == "--max-bytes" && i + 1 < argc) max_bytes = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
        else if (arg == "--smoke") smoke = true;
        else { std::cerr << "Unknown or incomplete argument: " << arg << "\n"; return 2; }
    }
    if (rounds == 0 || repeats < 3 || repeats > 101 || max_bytes < 1024) return 2;
    const CpuInfo35 cpu = detect_cpu35();
    std::cout << "MATRIXFLOW_PASS36_CPU logical_processors=" << cpu.logical
              << " avx2_supported=" << (cpu.avx2 ? "true" : "false")
              << " avx2_kernel_compiled=" << (MF35_AVX2_COMPILED ? "true" : "false")
              << " cache_source=" << cpu.cache_source
              << " l1_data_kb=" << cpu.l1_kb << " l2_kb=" << cpu.l2_kb
              << " l3_kb=" << cpu.l3_kb << "\n";
    if (!MF35_AVX2_COMPILED || !cpu.avx2) {
        std::cerr << "Pass36 requires an AVX2-enabled build on an AVX2-capable CPU/OS\n";
        return 4;
    }
    if (!validate_tails36()) {
        std::cerr << "Pass36 partial-block tail exactness failed\n";
        return 5;
    }
    std::cout << "PASS36_TAIL_TEST_OK cases=7\n";
    const std::array<size_t, 7> production_sizes = {
        16u * 1024u, 256u * 1024u, 1u * 1024u * 1024u, 4u * 1024u * 1024u,
        16u * 1024u * 1024u, 32u * 1024u * 1024u, 64u * 1024u * 1024u
    };
    const std::array<size_t, 7> smoke_sizes = {1024, 2048, 4096, 8192, 16384, 32768, 65536};
    const auto* selected_sizes = smoke ? &smoke_sizes : &production_sizes;
    std::cout << "PASS36_COLUMNS nodes,byte_state_bytes,bitplane_state_bytes,rounds,scalar_pack_ms,avx2_pack_ms,scalar_unpack_ms,swar_unpack_ms,avx2_byte_ms,scalar_convert_e2e_ms,fast_convert_e2e_ms,pack_speedup,unpack_speedup,avx2_over_scalar_convert_e2e,avx2_over_fast_convert_e2e,exact_match\n";
    for (size_t index = 0; index < selected_sizes->size(); ++index) {
        const size_t bytes = (*selected_sizes)[index];
        if (bytes > max_bytes) continue;
        if (!benchmark36(bytes, rounds, repeats)) return 1;
    }
    return 0;
}
#endif // MATRIXFLOW_PASS36_LIBRARY_ONLY
