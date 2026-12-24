// Pass44: direct algebraic-normal-form network for MatrixFlow's 4-bit GF(16) S-box.
#define main pass44_mesh_reference_main
#include "fp4_weighted_4d_mesh.cpp"
#undef main

#include <stdexcept>

static inline P4 sbox_anf44(const P4& x) {
    // ANF coefficients are generated from the existing scalar S-box table.
    // Monomials are shared between output bits; 10 ANDs form every non-linear term.
    const U64 x01 = x[0] & x[1];       // x0*x1
    const U64 x02 = x[0] & x[2];       // x0*x2
    const U64 x12 = x[1] & x[2];       // x1*x2
    const U64 x03 = x[0] & x[3];       // x0*x3
    const U64 x13 = x[1] & x[3];       // x1*x3
    const U64 x23 = x[2] & x[3];       // x2*x3
    const U64 x012 = x01 & x[2];       // x0*x1*x2
    const U64 x013 = x01 & x[3];       // x0*x1*x3
    const U64 x023 = x02 & x[3];       // x0*x2*x3
    const U64 x123 = x12 & x[3];       // x1*x2*x3
    const U64 one = ~U64(0);

    return {
        one ^ x[1] ^ x[2] ^ x[3] ^ x03 ^ x13 ^ x23 ^ x123,
        x[0] ^ x[1] ^ x[2] ^ x02 ^ x12 ^ x012 ^ x[3] ^ x123,
        x01 ^ x02 ^ x12 ^ x[3] ^ x13 ^ x013,
        one ^ x01 ^ x[2] ^ x02 ^ x[3] ^ x03 ^ x023
    };
}

static std::vector<P4> run_bits_anf44(const std::vector<P4>& src,
                                      const std::vector<P4>& input,
                                      int side, int iterations,
                                      const Masks& masks) {
    if (src.size() != input.size()) {
        throw std::runtime_error("Pass44 state/input size mismatch");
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
                        next[tile] = sbox_anf44(value);
                    }
                }
            }
        }
        current.swap(next);
    }
    return current;
}

static uint64_t checksum44(const std::vector<P4>& values) {
    uint64_t sum = 0x9e3779b97f4a7c15ULL;
    for (const P4& tile : values) {
        for (int bit = 0; bit < 4; ++bit) {
            sum ^= tile[bit] + 0x9e3779b97f4a7c15ULL + (sum << 6) + (sum >> 2);
        }
    }
    return sum;
}

static double median44(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static uint64_t sink44 = 0;

template <typename Function>
static double timed44(Function&& function, const std::vector<P4>& expected,
                      const char* label) {
    const auto begin = Clock::now();
    std::vector<P4> output = function();
    const auto end = Clock::now();
    if (output != expected) {
        throw std::runtime_error(std::string("Pass44 output mismatch: ") + label);
    }
    sink44 ^= checksum44(output);
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

static bool test_sbox44() {
    // Exhaustively cover every nibble at every lane over a rotating 64-node pattern.
    for (unsigned offset = 0; offset < 16; ++offset) {
        P4 pattern{};
        for (unsigned lane = 0; lane < 64; ++lane) {
            const unsigned symbol = (lane + offset) & 15u;
            for (unsigned bit = 0; bit < 4; ++bit) {
                if (symbol & (1u << bit)) pattern[bit] |= U64(1) << lane;
            }
        }
        if (sbox_anf44(pattern) != sbox(pattern)) {
            std::cerr << "Pass44 S-box lane-pattern mismatch offset=" << offset << "\n";
            return false;
        }
    }

    uint64_t state = 0xd1b54a32d192ed03ULL;
    for (int sample = 0; sample < 256; ++sample) {
        P4 value{};
        for (int bit = 0; bit < 4; ++bit) {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            value[bit] = state * 0x2545F4914F6CDD1DULL;
        }
        if (sbox_anf44(value) != sbox(value)) {
            std::cerr << "Pass44 S-box random-plane mismatch sample=" << sample << "\n";
            return false;
        }
    }
    return true;
}

static bool run_case44(int side, int iterations, int repeats) {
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
    const std::vector<P4> anf =
        run_bits_anf44(packed_state, packed_input, side, iterations, masks);
    if (anf != expected) {
        std::cerr << "Pass44 lattice differential mismatch at side=" << side << "\n";
        return false;
    }

    if (side == 2) {
        const std::vector<Grid> scalar =
            run_scalar(byte_state, byte_input, side, iterations);
        for (int tile = 0; tile < tile_count; ++tile) {
            if (dec(anf[tile]) != scalar[tile]) {
                std::cerr << "Pass44 scalar-oracle mismatch at tile=" << tile << "\n";
                return false;
            }
        }
    }

    auto baseline = [&]() {
        return timed44([&]() {
            return run_bits_optimized(packed_state, packed_input, side, iterations, masks);
        }, expected, "inverse-chain S-box");
    };
    auto candidate = [&]() {
        return timed44([&]() {
            return run_bits_anf44(packed_state, packed_input, side, iterations, masks);
        }, expected, "ANF S-box");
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

    const double base = median44(baseline_samples);
    const double fast = median44(candidate_samples);
    std::cout << std::fixed << std::setprecision(6)
      << "{\"topology\":\"heterogeneous_weighted_4d_torus\","
      << "\"tiles_per_axis\":" << side
      << ",\"nodes\":" << (static_cast<uint64_t>(tile_count) * 64u)
      << ",\"iterations\":" << iterations
      << ",\"exact_match\":true"
      << ",\"inverse_chain_sbox_ms\":" << base
      << ",\"anf_sbox_ms\":" << fast
      << ",\"inverse_chain_over_anf\":" << (fast > 0.0 ? base / fast : 0.0)
      << ",\"extra_topology_bytes\":0"
      << ",\"checksum\":" << checksum44(expected)
      << ",\"sink\":" << sink44 << "}\n";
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
        if (!test_sbox44()) {
            std::cerr << "Pass44 S-box exactness failed\n";
            return 3;
        }
        if (!run_case44(side, iterations, repeats)) {
            std::cerr << "Pass44 configuration or lattice exactness failure\n";
            return 4;
        }
    } catch (const std::exception& error) {
        std::cerr << "Pass44 failure: " << error.what() << "\n";
        return 5;
    }
    return 0;
}
