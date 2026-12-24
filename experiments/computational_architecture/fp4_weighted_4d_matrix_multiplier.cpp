// Pass42: test a precomputed GF(16) linear-map form for constant multiplication.
#define main pass42_mesh_reference_main
#include "fp4_weighted_4d_mesh.cpp"
#undef main

#include <stdexcept>

using MulMasks42 = std::array<std::array<uint8_t, 4>, 16>;

static const MulMasks42& constant_mul_masks42() {
    static const MulMasks42 masks = []() {
        MulMasks42 result{};
        for (int coefficient_value = 0; coefficient_value < 16; ++coefficient_value) {
            for (int output_bit = 0; output_bit < 4; ++output_bit) {
                uint8_t input_mask = 0;
                for (int input_bit = 0; input_bit < 4; ++input_bit) {
                    const uint8_t basis = static_cast<uint8_t>(1u << input_bit);
                    const uint8_t product = gf_scalar(basis, static_cast<uint8_t>(coefficient_value));
                    if (product & (1u << output_bit)) {
                        input_mask |= static_cast<uint8_t>(1u << input_bit);
                    }
                }
                result[coefficient_value][output_bit] = input_mask;
            }
        }
        return result;
    }();
    return masks;
}

static inline P4 mul_const_matrix42(const P4& value, int coefficient_value) {
    const auto& masks = constant_mul_masks42()[static_cast<unsigned>(coefficient_value) & 15u];
    P4 result{};
    for (int output_bit = 0; output_bit < 4; ++output_bit) {
        const uint8_t row = masks[output_bit];
        U64 plane = 0;
        if (row & 1u) plane ^= value[0];
        if (row & 2u) plane ^= value[1];
        if (row & 4u) plane ^= value[2];
        if (row & 8u) plane ^= value[3];
        result[output_bit] = plane;
    }
    return result;
}

static std::vector<P4> run_bits_matrix42(const std::vector<P4>& src,
                                         const std::vector<P4>& input,
                                         int side, int iterations,
                                         const Masks& masks) {
    if (src.size() != input.size()) {
        throw std::runtime_error("Pass42 state/input size mismatch");
    }
    auto current = src;
    std::vector<P4> next(src.size());
    const int stride_a = side * side * side;
    const int stride_b = side * side;
    const int stride_c = side;
    const int wrap_a = (side - 1) * stride_a;
    const int wrap_b = (side - 1) * stride_b;
    const int wrap_c = (side - 1) * stride_c;
    const int wrap_d = side - 1;

    for (int step = 0; step < iterations; ++step) {
        int tile = 0;
        for (int a = 0; a < side; ++a) {
            for (int b = 0; b < side; ++b) {
                for (int c = 0; c < side; ++c) {
                    for (int d = 0; d < side; ++d, ++tile) {
                        const int neighbours[8] = {
                            tile + (a == 0 ? wrap_a : -stride_a),
                            tile + (a + 1 == side ? -wrap_a : stride_a),
                            tile + (b == 0 ? wrap_b : -stride_b),
                            tile + (b + 1 == side ? -wrap_b : stride_b),
                            tile + (c == 0 ? wrap_c : -stride_c),
                            tile + (c + 1 == side ? -wrap_c : stride_c),
                            tile + (d == 0 ? wrap_d : -1),
                            tile + (d + 1 == side ? -wrap_d : 1)
                        };
                        P4 value = pxor(current[tile], input[tile]);
                        for (int dir = 0; dir < 8; ++dir) {
                            const int axis = dir / 2;
                            const int extent = EXT[axis];
                            const int stride = STR[axis];
                            P4 term{};
                            for (int bit = 0; bit < 4; ++bit) {
                                const U64 shifted = (dir & 1)
                                    ? plus_axis(current[tile][bit],
                                                current[neighbours[dir]][bit],
                                                masks.first[axis], stride, extent)
                                    : minus_axis(current[tile][bit],
                                                 current[neighbours[dir]][bit],
                                                 masks.last[axis], stride, extent);
                                term[bit] = shifted;
                            }
                            value = pxor(value, mul_const_matrix42(
                                term, coefficient(a, b, c, d, dir)));
                        }
                        next[tile] = sbox(value);
                    }
                }
            }
        }
        current.swap(next);
    }
    return current;
}

static uint64_t checksum42(const std::vector<P4>& values) {
    uint64_t sum = 0x9e3779b97f4a7c15ULL;
    for (const P4& tile : values) {
        for (int bit = 0; bit < 4; ++bit) {
            sum ^= tile[bit] + 0x9e3779b97f4a7c15ULL + (sum << 6) + (sum >> 2);
        }
    }
    return sum;
}

static double median42(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static uint64_t sink42 = 0;

template <typename Function>
static double timed42(Function&& function, const std::vector<P4>& expected,
                      const char* label) {
    const auto begin = Clock::now();
    std::vector<P4> output = function();
    const auto end = Clock::now();
    if (output != expected) {
        throw std::runtime_error(std::string("Pass42 output mismatch: ") + label);
    }
    sink42 ^= checksum42(output);
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

static bool run_case42(int side, int iterations, int repeats) {
    if (side < 2 || side > 32 || iterations < 1 || repeats < 3 || repeats > 51) {
        return false;
    }
    const int tile_count = side * side * side * side;
    std::vector<Grid> byte_state(tile_count), byte_input(tile_count);
    uint32_t seed = 0x4d463432u;
    for (int tile = 0; tile < tile_count; ++tile) {
        for (int node = 0; node < 64; ++node) {
            seed = seed * 1664525u + 1013904223u;
            byte_state[tile][node] = static_cast<uint8_t>((seed >> 24) & 15u);
            seed = seed * 1664525u + 1013904223u;
            byte_input[tile][node] = static_cast<uint8_t>((seed >> 24) & 15u);
        }
    }

    init_mul();
    Masks masks;
    std::vector<P4> packed_state(tile_count), packed_input(tile_count);
    for (int tile = 0; tile < tile_count; ++tile) {
        packed_state[tile] = enc(byte_state[tile]);
        packed_input[tile] = enc(byte_input[tile]);
    }

    const std::vector<P4> expected =
        run_bits_optimized(packed_state, packed_input, side, iterations, masks);
    const std::vector<P4> matrix =
        run_bits_matrix42(packed_state, packed_input, side, iterations, masks);
    if (matrix != expected) {
        std::cerr << "Pass42 preflight mismatch at side=" << side << "\n";
        return false;
    }

    if (side == 2) {
        const std::vector<Grid> scalar =
            run_scalar(byte_state, byte_input, side, iterations);
        for (int tile = 0; tile < tile_count; ++tile) {
            if (dec(matrix[tile]) != scalar[tile]) {
                std::cerr << "Pass42 scalar-oracle mismatch at tile=" << tile << "\n";
                return false;
            }
        }
    }

    auto baseline = [&]() {
        return timed42([&]() {
            return run_bits_optimized(packed_state, packed_input, side, iterations, masks);
        }, expected, "optimized dynamic constant multiplier");
    };
    auto candidate = [&]() {
        return timed42([&]() {
            return run_bits_matrix42(packed_state, packed_input, side, iterations, masks);
        }, expected, "precomputed matrix constant multiplier");
    };

    (void)baseline();
    (void)candidate();
    std::vector<double> baseline_samples, candidate_samples;
    baseline_samples.reserve(repeats);
    candidate_samples.reserve(repeats);
    for (int repeat = 0; repeat < repeats; ++repeat) {
        if ((repeat & 1) == 0) {
            baseline_samples.push_back(baseline());
            candidate_samples.push_back(candidate());
        } else {
            candidate_samples.push_back(candidate());
            baseline_samples.push_back(baseline());
        }
    }

    const double base = median42(baseline_samples);
    const double fast = median42(candidate_samples);
    std::cout << std::fixed << std::setprecision(6)
      << "{\"topology\":\"heterogeneous_weighted_4d_torus\","
      << "\"tiles_per_axis\":" << side
      << ",\"nodes\":" << (static_cast<uint64_t>(tile_count) * 64u)
      << ",\"iterations\":" << iterations
      << ",\"exact_match\":true"
      << ",\"optimized_current_mul_ms\":" << base
      << ",\"precomputed_matrix_mul_ms\":" << fast
      << ",\"current_over_matrix_mul\":" << (fast > 0.0 ? base / fast : 0.0)
      << ",\"extra_topology_bytes\":0"
      << ",\"checksum\":" << checksum42(expected)
      << ",\"sink\":" << sink42 << "}\n";
    return true;
}

int main(int argc, char** argv) {
    int side = 12;
    int iterations = 4;
    int repeats = 5;
    bool smoke = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--smoke") {
            smoke = true;
        } else if (arg == "--tiles" && i + 1 < argc) {
            side = std::atoi(argv[++i]);
        } else if (arg == "--iterations" && i + 1 < argc) {
            iterations = std::atoi(argv[++i]);
        } else if (arg == "--repeats" && i + 1 < argc) {
            repeats = std::atoi(argv[++i]);
        } else {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n";
            return 2;
        }
    }
    if (smoke) {
        side = 2;
        iterations = 2;
        repeats = 3;
    }
    try {
        if (!run_case42(side, iterations, repeats)) {
            std::cerr << "Pass42 configuration or exactness failure\n";
            return 3;
        }
    } catch (const std::exception& error) {
        std::cerr << "Pass42 failure: " << error.what() << "\n";
        return 4;
    }
    return 0;
}
