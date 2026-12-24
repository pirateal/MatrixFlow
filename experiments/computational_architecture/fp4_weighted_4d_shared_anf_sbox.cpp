// Pass46: benchmark the integrated shared-XOR ANF S-box against Pass44's ANF.
#define main pass46_mesh_reference_main
#include "fp4_weighted_4d_mesh.cpp"
#undef main

#include <stdexcept>

static uint64_t checksum46(const std::vector<P4>& values) {
    uint64_t sum = 0x9e3779b97f4a7c15ULL;
    for (const P4& tile : values) {
        for (int bit = 0; bit < 4; ++bit) {
            sum ^= tile[bit] + 0x9e3779b97f4a7c15ULL + (sum << 6) + (sum >> 2);
        }
    }
    return sum;
}

static double median46(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static uint64_t sink46 = 0;

template <typename Function>
static double timed46(Function&& function, const std::vector<P4>& expected,
                      const char* label) {
    const auto begin = Clock::now();
    std::vector<P4> output = function();
    const auto end = Clock::now();
    if (output != expected) {
        throw std::runtime_error(std::string("Pass46 output mismatch: ") + label);
    }
    sink46 ^= checksum46(output);
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

static bool test_sbox46() {
    for (unsigned offset = 0; offset < 16; ++offset) {
        P4 pattern{};
        for (unsigned lane = 0; lane < 64; ++lane) {
            const unsigned symbol = (lane + offset) & 15u;
            for (unsigned bit = 0; bit < 4; ++bit) {
                if (symbol & (1u << bit)) pattern[bit] |= U64(1) << lane;
            }
        }
        const P4 reference = sbox(pattern);
        if (sbox_anf(pattern) != reference ||
            sbox_anf_shared(pattern) != reference ||
            sbox_anf_shared(pattern) != sbox_anf(pattern)) {
            std::cerr << "Pass46 S-box lane-pattern mismatch offset=" << offset << "\n";
            return false;
        }
    }

    uint64_t state = 0xd1b54a32d192ed03ULL;
    for (int sample = 0; sample < 512; ++sample) {
        P4 value{};
        for (int bit = 0; bit < 4; ++bit) {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            value[bit] = state * 0x2545F4914F6CDD1DULL;
        }
        const P4 reference = sbox(value);
        if (sbox_anf(value) != reference || sbox_anf_shared(value) != reference) {
            std::cerr << "Pass46 random S-box mismatch sample=" << sample << "\n";
            return false;
        }
    }
    return true;
}

static bool run_case46(int side, int iterations, int repeats) {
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
        run_bits_optimized_anf(packed_state, packed_input, side, iterations, masks);
    const std::vector<P4> shared =
        run_bits_optimized_anf_shared(packed_state, packed_input, side, iterations, masks);
    if (shared != expected) {
        std::cerr << "Pass46 shared ANF lattice mismatch at side=" << side << "\n";
        return false;
    }

    if (side == 2) {
        const std::vector<Grid> scalar =
            run_scalar(byte_state, byte_input, side, iterations);
        for (int tile = 0; tile < tile_count; ++tile) {
            if (dec(shared[tile]) != scalar[tile]) {
                std::cerr << "Pass46 scalar-oracle mismatch at tile=" << tile << "\n";
                return false;
            }
        }
    }

    auto pass44 = [&]() {
        return timed46([&]() {
            return run_bits_optimized_anf(
                packed_state, packed_input, side, iterations, masks);
        }, expected, "Pass44 ANF");
    };
    auto pass46 = [&]() {
        return timed46([&]() {
            return run_bits_optimized_anf_shared(
                packed_state, packed_input, side, iterations, masks);
        }, expected, "Pass46 shared-XOR ANF");
    };

    (void)pass44();
    (void)pass46();
    std::vector<double> pass44_samples, pass46_samples;
    pass44_samples.reserve(repeats);
    pass46_samples.reserve(repeats);
    for (int repeat = 0; repeat < repeats; ++repeat) {
        if ((repeat & 1) == 0) {
            pass44_samples.push_back(pass44());
            pass46_samples.push_back(pass46());
        } else {
            pass46_samples.push_back(pass46());
            pass44_samples.push_back(pass44());
        }
    }

    const double base = median46(pass44_samples);
    const double candidate = median46(pass46_samples);
    std::cout << std::fixed << std::setprecision(6)
      << "{\"topology\":\"heterogeneous_weighted_4d_torus\","
      << "\"tiles_per_axis\":" << side
      << ",\"nodes\":" << (static_cast<uint64_t>(tile_count) * 64u)
      << ",\"iterations\":" << iterations
      << ",\"exact_match\":true"
      << ",\"pass44_anf_ms\":" << base
      << ",\"pass46_shared_anf_ms\":" << candidate
      << ",\"pass44_over_pass46\":" << (candidate > 0.0 ? base / candidate : 0.0)
      << ",\"extra_topology_bytes\":0"
      << ",\"production_shared_anf_kernel_exact\":true"
      << ",\"checksum\":" << checksum46(expected)
      << ",\"sink\":" << sink46 << "}\n";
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
        if (!test_sbox46()) {
            std::cerr << "Pass46 S-box exactness failed\n";
            return 3;
        }
        if (!run_case46(side, iterations, repeats)) {
            std::cerr << "Pass46 configuration or lattice exactness failure\n";
            return 4;
        }
    } catch (const std::exception& error) {
        std::cerr << "Pass46 failure: " << error.what() << "\n";
        return 5;
    }
    return 0;
}
