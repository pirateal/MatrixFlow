#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace mf {
using Clock = std::chrono::steady_clock;

struct Grid {
    std::size_t width{};
    std::size_t height{};
    std::vector<std::uint8_t> cells;

    Grid(std::size_t w, std::size_t h) : width(w), height(h), cells(w * h, 0) {
        if (w < 3 || h < 3) throw std::invalid_argument("grid dimensions must be >= 3");
    }
    std::uint8_t &at(std::size_t x, std::size_t y) { return cells[y * width + x]; }
    std::uint8_t at(std::size_t x, std::size_t y) const { return cells[y * width + x]; }
};

Grid random_grid(std::size_t width, std::size_t height, std::uint32_t seed) {
    Grid grid(width, height);
    std::mt19937 rng(seed);
    for (auto &cell : grid.cells) cell = static_cast<std::uint8_t>((rng() >> 8) & 1U);
    return grid;
}

Grid scalar_step(const Grid &current) {
    Grid next(current.width, current.height);
    const auto w = current.width;
    const auto h = current.height;
    for (std::size_t y = 0; y < h; ++y) {
        const std::size_t ym = (y + h - 1) % h;
        const std::size_t yp = (y + 1) % h;
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t xm = (x + w - 1) % w;
            const std::size_t xp = (x + 1) % w;
            const unsigned neighbours =
                current.at(xm, ym) + current.at(x, ym) + current.at(xp, ym) +
                current.at(xm, y)  +                         current.at(xp, y)  +
                current.at(xm, yp) + current.at(x, yp) + current.at(xp, yp);
            const bool alive = current.at(x, y) != 0;
            next.at(x, y) = static_cast<std::uint8_t>(neighbours == 3 || (alive && neighbours == 2));
        }
    }
    return next;
}

class PackedGrid {
public:
    std::size_t width;
    std::size_t height;
    std::size_t words_per_row;
    std::vector<std::uint64_t> words;

    PackedGrid(std::size_t w, std::size_t h)
        : width(w), height(h), words_per_row(w / 64), words(h * (w / 64), 0) {
        if (w < 64 || w % 64 != 0 || h < 3)
            throw std::invalid_argument("packed grid width must be >=64 and divisible by 64; height >=3");
    }

    static PackedGrid from_grid(const Grid &grid) {
        PackedGrid packed(grid.width, grid.height);
        for (std::size_t y = 0; y < grid.height; ++y) {
            for (std::size_t x = 0; x < grid.width; ++x) {
                if (grid.at(x, y)) packed.set(x, y);
            }
        }
        return packed;
    }

    void set(std::size_t x, std::size_t y) {
        words[y * words_per_row + (x / 64)] |= (std::uint64_t{1} << (x % 64));
    }

    Grid unpack() const {
        Grid grid(width, height);
        for (std::size_t y = 0; y < height; ++y) {
            for (std::size_t wi = 0; wi < words_per_row; ++wi) {
                const std::uint64_t value = words[y * words_per_row + wi];
                for (unsigned bit = 0; bit < 64; ++bit)
                    grid.at(wi * 64 + bit, y) = static_cast<std::uint8_t>((value >> bit) & 1U);
            }
        }
        return grid;
    }
};

// Bit at x-1 is moved into output bit x. The previous word wraps at x=0.
static inline std::uint64_t from_left(std::uint64_t word, std::uint64_t previous_word) {
    return (word << 1) | (previous_word >> 63);
}
// Bit at x+1 is moved into output bit x. The next word wraps at the row's right edge.
static inline std::uint64_t from_right(std::uint64_t word, std::uint64_t next_word) {
    return (word >> 1) | (next_word << 63);
}

PackedGrid bit_sliced_step(const PackedGrid &current) {
    PackedGrid next(current.width, current.height);
    const auto h = current.height;
    const auto nwords = current.words_per_row;

    for (std::size_t y = 0; y < h; ++y) {
        const std::size_t ym = (y + h - 1) % h;
        const std::size_t yp = (y + 1) % h;
        for (std::size_t wi = 0; wi < nwords; ++wi) {
            const std::size_t wm = (wi + nwords - 1) % nwords;
            const std::size_t wp = (wi + 1) % nwords;
            const auto top = current.words[ym * nwords + wi];
            const auto mid = current.words[y  * nwords + wi];
            const auto bot = current.words[yp * nwords + wi];

            const std::uint64_t neighbours[8] = {
                from_left(top, current.words[ym * nwords + wm]), top,
                from_right(top, current.words[ym * nwords + wp]),
                from_left(mid, current.words[y * nwords + wm]),
                from_right(mid, current.words[y * nwords + wp]),
                from_left(bot, current.words[yp * nwords + wm]), bot,
                from_right(bot, current.words[yp * nwords + wp])
            };

            // Four bit planes hold the per-cell population count 0..8.
            std::uint64_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
            for (const auto mask : neighbours) {
                std::uint64_t carry = mask;
                auto next_carry = p0 & carry; p0 ^= carry; carry = next_carry;
                next_carry = p1 & carry; p1 ^= carry; carry = next_carry;
                next_carry = p2 & carry; p2 ^= carry; carry = next_carry;
                p3 ^= carry;
            }

            const std::uint64_t low_two_zero = ~(p2 | p3);
            const std::uint64_t exactly_two = low_two_zero & p1 & ~p0;
            const std::uint64_t exactly_three = low_two_zero & p1 & p0;
            next.words[y * nwords + wi] = exactly_three | (mid & exactly_two);
        }
    }
    return next;
}

std::uint64_t digest(const Grid &grid) {
    // FNV-1a over dimensions and cell bytes; intended for reproducibility checks.
    std::uint64_t hash = 1469598103934665603ULL;
    auto mix = [&hash](std::uint8_t byte) { hash ^= byte; hash *= 1099511628211ULL; };
    for (unsigned i = 0; i < 8; ++i) mix(static_cast<std::uint8_t>((grid.width >> (i * 8)) & 0xff));
    for (unsigned i = 0; i < 8; ++i) mix(static_cast<std::uint8_t>((grid.height >> (i * 8)) & 0xff));
    for (auto cell : grid.cells) mix(cell);
    return hash;
}

void expect(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error("FAIL: " + message);
    std::cout << "PASS: " << message << '\n';
}

void test_patterns() {
    // Block still life, isolated from the toroidal edge.
    Grid block(64, 64);
    block.at(20, 20) = block.at(21, 20) = block.at(20, 21) = block.at(21, 21) = 1;
    const auto original_block = block.cells;
    auto block_packed = PackedGrid::from_grid(block);
    for (int gen = 0; gen < 8; ++gen) {
        block = scalar_step(block);
        block_packed = bit_sliced_step(block_packed);
        expect(block.cells == original_block, "scalar block remains unchanged at generation " + std::to_string(gen + 1));
        expect(block.cells == block_packed.unpack().cells, "packed block matches scalar at generation " + std::to_string(gen + 1));
    }

    // Blinker oscillator, period 2.
    Grid blinker(64, 64);
    blinker.at(30, 29) = blinker.at(30, 30) = blinker.at(30, 31) = 1;
    const auto original_blinker = blinker.cells;
    auto blinker_packed = PackedGrid::from_grid(blinker);
    blinker_packed = bit_sliced_step(blinker_packed);
    blinker_packed = bit_sliced_step(blinker_packed);
    expect(blinker_packed.unpack().cells == original_blinker, "blinker returns to initial state after two generations");

    // Glider: compare packed and scalar on every generation, including toroidal edge rules.
    Grid glider(64, 64);
    glider.at(1, 0) = 1; glider.at(2, 1) = 1;
    glider.at(0, 2) = glider.at(1, 2) = glider.at(2, 2) = 1;
    auto glider_ref = glider;
    auto glider_packed = PackedGrid::from_grid(glider);
    for (int gen = 0; gen < 40; ++gen) {
        glider_ref = scalar_step(glider_ref);
        glider_packed = bit_sliced_step(glider_packed);
        if (gen == 3) {
            Grid expected(64, 64);
            expected.at(2, 1) = 1; expected.at(3, 2) = 1;
            expected.at(1, 3) = expected.at(2, 3) = expected.at(3, 3) = 1;
            expect(glider_ref.cells == expected.cells, "glider advances one cell diagonally after four generations");
        }
        expect(glider_ref.cells == glider_packed.unpack().cells, "glider packed/scalar equivalence generation " + std::to_string(gen + 1));
    }

    // Seeded random boards exercise every bit lane and row/word wrapping.
    for (const auto &dimensions : {std::pair<std::size_t, std::size_t>{64, 64}, {128, 96}, {256, 64}}) {
        auto ref = random_grid(dimensions.first, dimensions.second, 0x4d46504U);
        auto packed = PackedGrid::from_grid(ref);
        for (int gen = 0; gen < 12; ++gen) {
            ref = scalar_step(ref);
            packed = bit_sliced_step(packed);
            expect(ref.cells == packed.unpack().cells,
                   "seeded random " + std::to_string(dimensions.first) + "x" + std::to_string(dimensions.second) +
                   " generation " + std::to_string(gen + 1));
        }
    }

    // Explicit horizontal wrap: a live pattern straddles the first/last word boundary.
    Grid wrap(128, 64);
    wrap.at(127, 20) = wrap.at(0, 20) = wrap.at(1, 20) = 1;
    auto wrap_ref = scalar_step(wrap);
    auto wrap_packed = bit_sliced_step(PackedGrid::from_grid(wrap)).unpack();
    expect(wrap_ref.cells == wrap_packed.cells, "horizontal toroidal wrap across packed-word boundary");
}

struct TimedResult { double seconds; std::uint64_t digest; double updates_per_second; };

template <typename Step>
TimedResult benchmark(const Grid &initial, unsigned generations, Step step) {
    Grid grid = initial;
    const auto start = Clock::now();
    for (unsigned i = 0; i < generations; ++i) grid = step(grid);
    const auto stop = Clock::now();
    const double seconds = std::chrono::duration<double>(stop - start).count();
    const auto updates = static_cast<double>(grid.width) * static_cast<double>(grid.height) * generations;
    return {seconds, digest(grid), updates / seconds};
}

TimedResult benchmark_packed(const Grid &initial, unsigned generations) {
    auto packed = PackedGrid::from_grid(initial);
    const auto start = Clock::now();
    for (unsigned i = 0; i < generations; ++i) packed = bit_sliced_step(packed);
    const auto stop = Clock::now();
    const double seconds = std::chrono::duration<double>(stop - start).count();
    const auto updates = static_cast<double>(initial.width) * static_cast<double>(initial.height) * generations;
    return {seconds, digest(packed.unpack()), updates / seconds};
}

void run_benchmark(bool quick) {
    const std::vector<std::size_t> sizes = quick ? std::vector<std::size_t>{128, 256} : std::vector<std::size_t>{256, 512, 1024, 2048};
    const unsigned generations = quick ? 3 : 8;
    std::cout << "\nBENCHMARK, seed=0x4d46504, generations=" << generations << '\n';
    std::cout << "size,scalar_Mcell_updates_s,packed_Mcell_updates_s,speedup,exact_match\n";
    for (const auto size : sizes) {
        const Grid initial = random_grid(size, size, 0x4d46504U);
        const auto scalar_start = Clock::now();
        Grid scalar_grid = initial;
        for (unsigned i = 0; i < generations; ++i) scalar_grid = scalar_step(scalar_grid);
        const auto scalar_stop = Clock::now();
        const double scalar_seconds = std::chrono::duration<double>(scalar_stop - scalar_start).count();
        const double updates = static_cast<double>(size) * static_cast<double>(size) * generations;
        const double scalar_rate = updates / scalar_seconds;

        const auto packed = benchmark_packed(initial, generations);
        const auto scalar_digest = digest(scalar_grid);
        const bool exact = scalar_digest == packed.digest;
        std::cout << size << 'x' << size << ','
                  << std::fixed << std::setprecision(3) << scalar_rate / 1.0e6 << ','
                  << packed.updates_per_second / 1.0e6 << ','
                  << packed.updates_per_second / scalar_rate << ','
                  << (exact ? "true" : "false") << '\n';
        if (!exact) throw std::runtime_error("benchmark final state mismatch at " + std::to_string(size));
    }
}

} // namespace mf

int main(int argc, char **argv) {
    try {
        bool quick = false;
        bool run_bench = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--quick") { quick = true; run_bench = true; }
            else if (arg == "--benchmark") run_bench = true;
            else if (arg == "--self-test") {}
            else if (arg == "--help") {
                std::cout << "Usage: conway_life [--self-test] [--quick] [--benchmark]\n";
                return 0;
            } else throw std::invalid_argument("unknown argument: " + arg);
        }
        std::cout << "MatrixFlow Conway Life — scalar reference vs packed bit-sliced kernel\n";
        mf::test_patterns();
        std::cout << "All correctness tests passed.\n";
        if (run_bench) mf::run_benchmark(quick);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}