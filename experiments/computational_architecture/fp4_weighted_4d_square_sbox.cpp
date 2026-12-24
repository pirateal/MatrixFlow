// Pass43: replace general GF(16) squaring inside the inverse-affine S-box
// with its exact fixed linear map over four 64-bit bit planes.
#define main pass43_mesh_reference_main
#include "fp4_weighted_4d_mesh.cpp"
#undef main

#include <stdexcept>

static inline P4 gf_square43(const P4& value) {
    // In GF(16) with x^4 + x + 1:
    // (a0+a1*x+a2*x^2+a3*x^3)^2
    // = (a0+a2) + a2*x + (a1+a3)*x^2 + a3*x^3.
    return {
        value[0] ^ value[2],
        value[2],
        value[1] ^ value[3],
        value[3]
    };
}

static inline P4 sbox_square43(const P4& value) {
    // x^14 = x^2 * x^4 * x^8; x^2, x^4 and x^8 are linear squarings.
    const P4 x2 = gf_square43(value);
    const P4 x4 = gf_square43(x2);
    const P4 x8 = gf_square43(x4);
    const P4 inverse = gf_mul(gf_mul(x2, x4), x8);
    return {~inverse[3], inverse[0], inverse[1], ~inverse[2]};
}

static std::vector<P4> run_bits_square43(const std::vector<P4>& src,
                                         const std::vector<P4>& input,
                                         int side, int iterations,
                                         const Masks& masks) {
    if (src.size() != input.size()) {
        throw std::runtime_error("Pass43 state/input size mismatch");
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
                            value = pxor(value, mul_const(
                                term, coefficient(a, b, c, d, dir)));
                        }
                        next[tile] = sbox_square43(value);
                    }
                }
            }
        }
        current.swap(next);
    }
    return current;
}

static uint64_t checksum43(const std::vector<P4>& values) {
    uint64_t sum = 0x9e3779b97f4a7c15ULL;
    for (const P4& tile : values) {
        for (int bit = 0; bit < 4; ++bit) {
            sum ^= tile[bit] + 0x9e3779b97f4a7c15ULL + (sum << 6) + (sum >> 2);
        }
    }
    return sum;
}

static double median43(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static uint64_t sink43 = 0;

template <typename Function>
static double timed43(Function&& function, const std::vector<P4>& expected,
                      const char* label) {
    const auto begin = Clock::now();
    std::vector<P4> output = function();
    const auto end = Clock::now();
    if (output != expected) {
        throw std::runtime_error(std::string("Pass43 output mismatch: ") + label);
    }
    sink43 ^= checksum43(output);
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

static bool test_sbox43() {
    // Fill all 64 lanes with every nibble value, repeating four times.
    for (unsigned offset = 0; offset < 16; ++offset) {
        P4 pattern{};
        for (unsigned lane = 0; lane < 64; ++lane) {
            const unsigned symbol = (lane + offset) & 15u;
            for (unsigned bit = 0; bit < 4; ++bit) {
                if (symbol & (1u << bit)) pattern[bit] |= U64(1) << lane;
            }
        }
        if (sbox_square43(pattern) != sbox(pattern)) {
            std::cerr << "Pass43 S-box exhaustive lane-pattern mismatch offset="
                      << offset << "\n";
            return false;
        }
    }

    // Also cover independent random 64-bit planes, not only repeated nibble patterns.
    uint64_t state = 0x9e3779b97f4a7c15ULL;
    for (int sample = 0; sample < 128; ++sample) {
        P4 value{};
        for (int bit = 0; bit < 4; ++bit) {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            value[bit] = state * 0x2545F4914F6CDD1DULL;
        }
        if (sbox_square43(value) != sbox(value)) {
            std::cerr << "Pass43 random S-box mismatch sample=" << sample << "\n";
            return false;
        }
    }
    return true;
}

static bool run_case43(int side, int iterations, int repeats) {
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
    const std::vector<P4> specialized =
        run_bits_square43(packed_state, packed_input, side, iterations, masks);
    if (specialized != expected) {
        std::cerr << "Pass43 lattice differential mismatch at side=" << side << "\n";
        return false;
    }

    if (side == 2) {
        const std::vector<Grid> scalar =
            run_scalar(byte_state, byte_input, side, iterations);
        for (int tile = 0; tile < tile_count; ++tile) {
            if (dec(specialized[tile]) != scalar[tile]) {
                std::cerr << "Pass43 scalar-oracle mismatch at tile=" << tile << "\n";
                return false;
            }
        }
    }

    auto baseline = [&]() {
        return timed43([&]() {
            return run_bits_optimized(packed_state, packed_input, side, iterations, masks);
        }, expected, "general GF16 squaring");
    };
    auto candidate = [&]() {
        return timed43([&]() {
            return run_bits_square43(packed_state, packed_input, side, iterations, masks);
        }, expected, "specialized linear squaring");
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

    const double base = median43(baseline_samples);
    const double fast = median43(candidate_samples);
    std::cout << std::fixed << std::setprecision(6)
      << "{\"topology\":\"heterogeneous_weighted_4d_torus\","
      << "\"tiles_per_axis\":" << side
      << ",\"nodes\":" << (static_cast<uint64_t>(tile_count) * 64u)
      << ",\"iterations\":" << iterations
      << ",\"exact_match\":true"
      << ",\"current_sbox_ms\":" << base
      << ",\"linear_square_sbox_ms\":" << fast
      << ",\"current_over_linear_square_sbox\":" << (fast > 0.0 ? base / fast : 0.0)
      << ",\"extra_topology_bytes\":0"
      << ",\"checksum\":" << checksum43(expected)
      << ",\"sink\":" << sink43 << "}\n";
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
        if (!test_sbox43()) {
            std::cerr << "Pass43 S-box unit exactness failed\n";
            return 3;
        }
        if (!run_case43(side, iterations, repeats)) {
            std::cerr << "Pass43 configuration or lattice exactness failure\n";
            return 4;
        }
    } catch (const std::exception& error) {
        std::cerr << "Pass43 failure: " << error.what() << "\n";
        return 5;
    }
    return 0;
}
