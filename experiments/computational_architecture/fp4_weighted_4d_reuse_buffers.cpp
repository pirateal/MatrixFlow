// Pass 39: reusable output buffers and stride-based periodic neighbours
// for the weighted heterogeneous 4D bit-sliced MatrixFlow lattice.
#define main pass39_mesh_reference_main
#include "fp4_weighted_4d_mesh.cpp"
#undef main

#include <stdexcept>

static uint64_t pass39_sink = 0;

static std::vector<P4> run_bits_reuse(const std::vector<P4>& src,
                                      const std::vector<P4>& input,
                                      int side, int iterations,
                                      const Masks& masks) {
    if (src.size() != input.size()) {
        throw std::runtime_error("Pass39 state/input size mismatch");
    }
    std::vector<P4> current = src;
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
                            const int weight = coefficient(a, b, c, d, dir);
                            value = pxor(value, mul_const(term, weight));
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

static uint64_t checksum_planes39(const std::vector<P4>& values) {
    uint64_t sum = 0x9e3779b97f4a7c15ULL;
    for (const P4& tile : values) {
        for (int bit = 0; bit < 4; ++bit) {
            sum ^= tile[bit] + 0x9e3779b97f4a7c15ULL + (sum << 6) + (sum >> 2);
        }
    }
    return sum;
}

static double median39(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <typename Function>
static double timed_checked39(Function&& function,
                              const std::vector<P4>& expected,
                              const char* label) {
    const auto begin = Clock::now();
    std::vector<P4> output = function();
    const auto end = Clock::now();
    if (output != expected) {
        throw std::runtime_error(std::string("Pass39 output mismatch: ") + label);
    }
    pass39_sink ^= checksum_planes39(output);
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

static bool run_case39(int side, int iterations, int repeats) {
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

    // The existing Pass14 bit-sliced implementation is the differential reference.
    const std::vector<P4> expected =
        run_bits(packed_state, packed_input, side, iterations, masks);
    const std::vector<P4> optimized =
        run_bits_reuse(packed_state, packed_input, side, iterations, masks);
    if (optimized != expected) {
        std::cerr << "Pass39 preflight mismatch at side=" << side << "\n";
        return false;
    }

    // For the small CI smoke case, also verify against the independent byte oracle.
    if (side == 2) {
        const std::vector<Grid> scalar =
            run_scalar(byte_state, byte_input, side, iterations);
        for (int tile = 0; tile < tile_count; ++tile) {
            if (dec(optimized[tile]) != scalar[tile]) {
                std::cerr << "Pass39 scalar-oracle mismatch at tile=" << tile << "\n";
                return false;
            }
        }
    }

    auto baseline = [&]() {
        return timed_checked39(
            [&]() { return run_bits(packed_state, packed_input, side, iterations, masks); },
            expected, "Pass14 baseline");
    };
    auto reused = [&]() {
        return timed_checked39(
            [&]() { return run_bits_reuse(packed_state, packed_input, side, iterations, masks); },
            expected, "Pass39 reusable buffers");
    };

    // Warm both paths, then alternate order to reduce systematic timing bias.
    (void)baseline();
    (void)reused();
    std::vector<double> baseline_samples, reuse_samples;
    baseline_samples.reserve(repeats);
    reuse_samples.reserve(repeats);
    for (int repeat = 0; repeat < repeats; ++repeat) {
        if ((repeat & 1) == 0) {
            baseline_samples.push_back(baseline());
            reuse_samples.push_back(reused());
        } else {
            reuse_samples.push_back(reused());
            baseline_samples.push_back(baseline());
        }
    }

    const double baseline_ms = median39(baseline_samples);
    const double reuse_ms = median39(reuse_samples);
    const uint64_t nodes = static_cast<uint64_t>(tile_count) * 64u;
    std::cout << std::fixed << std::setprecision(6)
      << "{\"topology\":\"heterogeneous_weighted_4d_torus\","
      << "\"tiles_per_axis\":" << side
      << ",\"nodes\":" << nodes
      << ",\"iterations\":" << iterations
      << ",\"exact_match\":true"
      << ",\"baseline_vector_allocations_per_call\":" << (iterations + 1)
      << ",\"reused_vector_allocations_per_call\":2"
      << ",\"baseline_ms\":" << baseline_ms
      << ",\"reuse_buffers_stride_neighbours_ms\":" << reuse_ms
      << ",\"baseline_over_optimized\":" << (reuse_ms > 0.0 ? baseline_ms / reuse_ms : 0.0)
      << ",\"additional_topology_bytes\":0"
      << ",\"checksum\":" << checksum_planes39(expected)
      << ",\"sink\":" << pass39_sink << "}\n";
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
        if (!run_case39(side, iterations, repeats)) {
            std::cerr << "Pass39 configuration or exactness failure\n";
            return 3;
        }
    } catch (const std::exception& error) {
        std::cerr << "Pass39 failure: " << error.what() << "\n";
        return 4;
    }
    return 0;
}
