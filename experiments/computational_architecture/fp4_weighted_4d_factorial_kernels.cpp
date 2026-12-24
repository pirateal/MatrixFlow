// Pass40: factorial comparison of buffer reuse and stride-based 4D neighbour indexing.
#define main pass40_mesh_reference_main
#include "fp4_weighted_4d_mesh.cpp"
#undef main

#include <stdexcept>

static uint64_t pass40_sink = 0;

template <bool ReuseBuffers, bool DirectNeighbours>
static std::vector<P4> run_bits_factorial40(const std::vector<P4>& src,
                                             const std::vector<P4>& input,
                                             int side, int iterations,
                                             const Masks& masks) {
    if (src.size() != input.size()) {
        throw std::runtime_error("Pass40 state/input size mismatch");
    }
    std::vector<P4> current = src;

    const int stride_a = side * side * side;
    const int stride_b = side * side;
    const int stride_c = side;
    const int wrap_a = (side - 1) * stride_a;
    const int wrap_b = (side - 1) * stride_b;
    const int wrap_c = (side - 1) * stride_c;
    const int wrap_d = side - 1;

    auto update = [&](const std::vector<P4>& old_state, std::vector<P4>& new_state) {
        for (int a = 0; a < side; ++a) {
            for (int b = 0; b < side; ++b) {
                for (int c = 0; c < side; ++c) {
                    for (int d = 0; d < side; ++d) {
                        const int tile = tile_index(a, b, c, d, side);
                        int neighbours[8];
                        if constexpr (DirectNeighbours) {
                            neighbours[0] = tile + (a == 0 ? wrap_a : -stride_a);
                            neighbours[1] = tile + (a + 1 == side ? -wrap_a : stride_a);
                            neighbours[2] = tile + (b == 0 ? wrap_b : -stride_b);
                            neighbours[3] = tile + (b + 1 == side ? -wrap_b : stride_b);
                            neighbours[4] = tile + (c == 0 ? wrap_c : -stride_c);
                            neighbours[5] = tile + (c + 1 == side ? -wrap_c : stride_c);
                            neighbours[6] = tile + (d == 0 ? wrap_d : -1);
                            neighbours[7] = tile + (d + 1 == side ? -wrap_d : 1);
                        } else {
                            neighbours[0] = tile_index((a + side - 1) % side, b, c, d, side);
                            neighbours[1] = tile_index((a + 1) % side, b, c, d, side);
                            neighbours[2] = tile_index(a, (b + side - 1) % side, c, d, side);
                            neighbours[3] = tile_index(a, (b + 1) % side, c, d, side);
                            neighbours[4] = tile_index(a, b, (c + side - 1) % side, d, side);
                            neighbours[5] = tile_index(a, b, (c + 1) % side, d, side);
                            neighbours[6] = tile_index(a, b, c, (d + side - 1) % side, side);
                            neighbours[7] = tile_index(a, b, c, (d + 1) % side, side);
                        }

                        P4 value = pxor(old_state[tile], input[tile]);
                        for (int dir = 0; dir < 8; ++dir) {
                            const int axis = dir / 2;
                            const int extent = EXT[axis];
                            const int stride = STR[axis];
                            P4 term{};
                            for (int bit = 0; bit < 4; ++bit) {
                                const U64 shifted = (dir & 1)
                                    ? plus_axis(old_state[tile][bit],
                                                old_state[neighbours[dir]][bit],
                                                masks.first[axis], stride, extent)
                                    : minus_axis(old_state[tile][bit],
                                                 old_state[neighbours[dir]][bit],
                                                 masks.last[axis], stride, extent);
                                term[bit] = shifted;
                            }
                            value = pxor(value, mul_const(term, coefficient(a, b, c, d, dir)));
                        }
                        new_state[tile] = sbox(value);
                    }
                }
            }
        }
    };

    if constexpr (ReuseBuffers) {
        std::vector<P4> next(src.size());
        for (int step = 0; step < iterations; ++step) {
            update(current, next);
            current.swap(next);
        }
    } else {
        for (int step = 0; step < iterations; ++step) {
            std::vector<P4> next(src.size());
            update(current, next);
            current.swap(next);
        }
    }
    return current;
}

static uint64_t checksum40(const std::vector<P4>& values) {
    uint64_t sum = 0x9e3779b97f4a7c15ULL;
    for (const P4& tile : values) {
        for (int bit = 0; bit < 4; ++bit) {
            sum ^= tile[bit] + 0x9e3779b97f4a7c15ULL + (sum << 6) + (sum >> 2);
        }
    }
    return sum;
}

static double median40(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <typename Function>
static double timed_checked40(Function&& function,
                              const std::vector<P4>& expected,
                              const char* label) {
    const auto begin = Clock::now();
    std::vector<P4> output = function();
    const auto end = Clock::now();
    if (output != expected) {
        throw std::runtime_error(std::string("Pass40 output mismatch: ") + label);
    }
    pass40_sink ^= checksum40(output);
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

static bool run_case40(int side, int iterations, int repeats) {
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
        run_bits_factorial40<false, false>(packed_state, packed_input, side, iterations, masks);
    const std::vector<P4> reuse_only =
        run_bits_factorial40<true, false>(packed_state, packed_input, side, iterations, masks);
    const std::vector<P4> stride_only =
        run_bits_factorial40<false, true>(packed_state, packed_input, side, iterations, masks);
    const std::vector<P4> combined_factorial =
        run_bits_factorial40<true, true>(packed_state, packed_input, side, iterations, masks);
    // The callable implementation in the main 4D source is the production candidate.
    const std::vector<P4> combined =
        run_bits_optimized(packed_state, packed_input, side, iterations, masks);

    if (reuse_only != expected || stride_only != expected ||
        combined_factorial != expected || combined != expected) {
        std::cerr << "Pass40 differential exactness failure at side=" << side << "\n";
        return false;
    }

    if (side == 2) {
        const std::vector<Grid> scalar =
            run_scalar(byte_state, byte_input, side, iterations);
        for (int tile = 0; tile < tile_count; ++tile) {
            if (dec(combined[tile]) != scalar[tile]) {
                std::cerr << "Pass40 scalar-oracle mismatch at tile=" << tile << "\n";
                return false;
            }
        }
    }

    auto sample = [&](int variant) -> double {
        switch (variant) {
        case 0:
            return timed_checked40([&]() {
                return run_bits_factorial40<false, false>(
                    packed_state, packed_input, side, iterations, masks);
            }, expected, "baseline");
        case 1:
            return timed_checked40([&]() {
                return run_bits_factorial40<true, false>(
                    packed_state, packed_input, side, iterations, masks);
            }, expected, "reuse only");
        case 2:
            return timed_checked40([&]() {
                return run_bits_factorial40<false, true>(
                    packed_state, packed_input, side, iterations, masks);
            }, expected, "stride only");
        default:
            return timed_checked40([&]() {
                return run_bits_optimized(
                    packed_state, packed_input, side, iterations, masks);
            }, expected, "combined callable kernel");
        }
    };

    for (int variant = 0; variant < 4; ++variant) (void)sample(variant);
    std::vector<double> timings[4];
    for (int variant = 0; variant < 4; ++variant) timings[variant].reserve(repeats);
    for (int repeat = 0; repeat < repeats; ++repeat) {
        for (int offset = 0; offset < 4; ++offset) {
            const int variant = (offset + repeat) % 4;
            timings[variant].push_back(sample(variant));
        }
    }

    const double base = median40(timings[0]);
    const double reuse = median40(timings[1]);
    const double stride = median40(timings[2]);
    const double both = median40(timings[3]);
    const uint64_t nodes = static_cast<uint64_t>(tile_count) * 64u;
    std::cout << std::fixed << std::setprecision(6)
      << "{\"topology\":\"heterogeneous_weighted_4d_torus\","
      << "\"tiles_per_axis\":" << side
      << ",\"nodes\":" << nodes
      << ",\"iterations\":" << iterations
      << ",\"exact_match\":true"
      << ",\"baseline_ms\":" << base
      << ",\"reuse_only_ms\":" << reuse
      << ",\"stride_only_ms\":" << stride
      << ",\"combined_ms\":" << both
      << ",\"baseline_over_reuse_only\":" << (reuse > 0.0 ? base / reuse : 0.0)
      << ",\"baseline_over_stride_only\":" << (stride > 0.0 ? base / stride : 0.0)
      << ",\"baseline_over_combined\":" << (both > 0.0 ? base / both : 0.0)
      << ",\"extra_topology_bytes\":0"
      << ",\"production_kernel_exact\":true"
      << ",\"checksum\":" << checksum40(expected)
      << ",\"sink\":" << pass40_sink << "}\n";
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
        if (!run_case40(side, iterations, repeats)) {
            std::cerr << "Pass40 configuration or exactness failure\n";
            return 3;
        }
    } catch (const std::exception& error) {
        std::cerr << "Pass40 failure: " << error.what() << "\n";
        return 4;
    }
    return 0;
}
