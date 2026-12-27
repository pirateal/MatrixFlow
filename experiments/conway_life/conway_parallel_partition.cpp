#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <iomanip>
#include <mutex>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace mf {
using Clock = std::chrono::steady_clock;

struct Grid {
    std::size_t w, h;
    std::vector<std::uint8_t> data;
    Grid(std::size_t width, std::size_t height) : w(width), h(height), data(width * height, 0) {
        if (w < 6 || h < 6) throw std::invalid_argument("grid must be at least 6x6");
    }
    std::uint8_t &at(std::size_t x, std::size_t y) { return data[y * w + x]; }
    std::uint8_t at(std::size_t x, std::size_t y) const { return data[y * w + x]; }
};

Grid seeded_grid(std::size_t w, std::size_t h, std::uint32_t seed) {
    Grid g(w, h);
    std::mt19937 rng(seed);
    for (auto &cell : g.data) cell = static_cast<std::uint8_t>((rng() >> 8) & 1U);
    return g;
}

Grid scalar_step(const Grid &src) {
    Grid dst(src.w, src.h);
    for (std::size_t y = 0; y < src.h; ++y) {
        const auto ym = (y + src.h - 1) % src.h;
        const auto yp = (y + 1) % src.h;
        for (std::size_t x = 0; x < src.w; ++x) {
            const auto xm = (x + src.w - 1) % src.w;
            const auto xp = (x + 1) % src.w;
            const unsigned n =
                src.at(xm, ym) + src.at(x, ym) + src.at(xp, ym) +
                src.at(xm, y)  +                  src.at(xp, y)  +
                src.at(xm, yp) + src.at(x, yp) + src.at(xp, yp);
            const bool alive = src.at(x, y) != 0;
            dst.at(x, y) = static_cast<std::uint8_t>(n == 3 || (alive && n == 2));
        }
    }
    return dst;
}

struct PackedGrid {
    std::size_t w, h, row_words;
    std::vector<std::uint64_t> words;

    PackedGrid(std::size_t width, std::size_t height)
        : w(width), h(height), row_words(width / 64), words(height * (width / 64), 0) {
        if (w < 64 || w % 64 != 0 || h < 3)
            throw std::invalid_argument("packed grid width must be a multiple of 64 and height >= 3");
    }
    static PackedGrid pack(const Grid &g) {
        PackedGrid p(g.w, g.h);
        for (std::size_t y = 0; y < g.h; ++y)
            for (std::size_t x = 0; x < g.w; ++x)
                if (g.at(x, y)) p.words[y * p.row_words + x / 64] |= (std::uint64_t{1} << (x % 64));
        return p;
    }
    Grid unpack() const {
        Grid g(w, h);
        for (std::size_t y = 0; y < h; ++y)
            for (std::size_t wi = 0; wi < row_words; ++wi) {
                const auto word = words[y * row_words + wi];
                for (unsigned b = 0; b < 64; ++b)
                    g.at(wi * 64 + b, y) = static_cast<std::uint8_t>((word >> b) & 1U);
            }
        return g;
    }
};

inline std::uint64_t from_left(std::uint64_t word, std::uint64_t prev) {
    return (word << 1) | (prev >> 63);
}
inline std::uint64_t from_right(std::uint64_t word, std::uint64_t next) {
    return (word >> 1) | (next << 63);
}

void packed_rows(const PackedGrid &src, PackedGrid &dst, std::size_t y_begin, std::size_t y_end) {
    const auto nwords = src.row_words;
    for (std::size_t y = y_begin; y < y_end; ++y) {
        const auto ym = (y + src.h - 1) % src.h;
        const auto yp = (y + 1) % src.h;
        for (std::size_t wi = 0; wi < nwords; ++wi) {
            const auto wm = (wi + nwords - 1) % nwords;
            const auto wp = (wi + 1) % nwords;
            const auto top = src.words[ym * nwords + wi];
            const auto mid = src.words[y  * nwords + wi];
            const auto bot = src.words[yp * nwords + wi];

            const std::uint64_t masks[8] = {
                from_left(top, src.words[ym * nwords + wm]), top,
                from_right(top, src.words[ym * nwords + wp]),
                from_left(mid, src.words[y * nwords + wm]),
                from_right(mid, src.words[y * nwords + wp]),
                from_left(bot, src.words[yp * nwords + wm]), bot,
                from_right(bot, src.words[yp * nwords + wp])
            };

            // Ripple the eight 1-bit neighbour masks through four population-count planes.
            std::uint64_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
            for (const auto mask : masks) {
                std::uint64_t carry = mask;
                auto c = p0 & carry; p0 ^= carry; carry = c;
                c = p1 & carry; p1 ^= carry; carry = c;
                c = p2 & carry; p2 ^= carry; carry = c;
                p3 ^= carry;
            }
            const auto upper_clear = ~(p2 | p3);
            const auto exactly_two = upper_clear & p1 & ~p0;
            const auto exactly_three = upper_clear & p1 & p0;
            dst.words[y * nwords + wi] = exactly_three | (mid & exactly_two);
        }
    }
}

class PersistentRowPool {
public:
    PersistentRowPool(unsigned requested_threads, std::size_t rows)
        : thread_count_(std::max(1U, std::min<unsigned>(
              requested_threads, static_cast<unsigned>(rows)))),
          row_count_(rows) {
        // A one-thread pool executes directly on the calling thread.
        if (thread_count_ > 1) {
            workers_.reserve(thread_count_);
            for (unsigned tid = 0; tid < thread_count_; ++tid)
                workers_.emplace_back([this, tid] { worker_loop(tid); });
        }
    }

    PersistentRowPool(const PersistentRowPool &) = delete;
    PersistentRowPool &operator=(const PersistentRowPool &) = delete;

    ~PersistentRowPool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        start_cv_.notify_all();
        for (auto &worker : workers_)
            if (worker.joinable()) worker.join();
    }

    void step(const PackedGrid &src, PackedGrid &dst) {
        if (src.h != row_count_ || dst.h != row_count_ ||
            src.w != dst.w || src.h != dst.h)
            throw std::invalid_argument("persistent row pool grid dimensions changed");

        if (thread_count_ == 1) {
            packed_rows(src, dst, 0, src.h);
            return;
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            src_ = &src;
            dst_ = &dst;
            completed_ = 0;
            ++epoch_;
        }
        start_cv_.notify_all();

        std::unique_lock<std::mutex> lock(mutex_);
        done_cv_.wait(lock, [this] { return completed_ == thread_count_; });
    }

    unsigned thread_count() const { return thread_count_; }

private:
    void worker_loop(unsigned tid) {
        std::uint64_t last_seen = 0;
        for (;;) {
            const PackedGrid *src = nullptr;
            PackedGrid *dst = nullptr;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                start_cv_.wait(lock, [this, &last_seen] {
                    return stopping_ || epoch_ != last_seen;
                });
                if (stopping_) return;
                last_seen = epoch_;
                src = src_;
                dst = dst_;
            }

            const std::size_t begin = row_count_ * tid / thread_count_;
            const std::size_t end = row_count_ * (tid + 1) / thread_count_;
            packed_rows(*src, *dst, begin, end);

            {
                std::lock_guard<std::mutex> lock(mutex_);
                ++completed_;
                if (completed_ == thread_count_) done_cv_.notify_one();
            }
        }
    }

    unsigned thread_count_;
    std::size_t row_count_;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable start_cv_, done_cv_;
    bool stopping_ = false;
    std::uint64_t epoch_ = 0;
    unsigned completed_ = 0;
    const PackedGrid *src_ = nullptr;
    PackedGrid *dst_ = nullptr;
};

struct TileWithHalostruct TileWithHalo {
    std::size_t tile_w, tile_h;
    std::vector<std::uint8_t> cells; // (tile_w + 2) x (tile_h + 2)
    TileWithHalo(std::size_t tw, std::size_t th)
        : tile_w(tw), tile_h(th), cells((tw + 2) * (th + 2), 0) {}
    std::uint8_t &at(std::size_t x, std::size_t y) { return cells[y * (tile_w + 2) + x]; }
    std::uint8_t at(std::size_t x, std::size_t y) const { return cells[y * (tile_w + 2) + x]; }
};

void update_quadrant(const Grid &src, Grid &dst,
                     std::size_t x0, std::size_t y0,
                     std::size_t tile_w, std::size_t tile_h) {
    TileWithHalo tile(tile_w, tile_h);
    // Build a one-cell halo. Toroidal wrap is applied at the global board boundary.
    for (std::size_t ly = 0; ly < tile_h + 2; ++ly) {
        const auto gy = (y0 + ly + src.h - 1) % src.h;
        for (std::size_t lx = 0; lx < tile_w + 2; ++lx) {
            const auto gx = (x0 + lx + src.w - 1) % src.w;
            tile.at(lx, ly) = src.at(gx, gy);
        }
    }

    // Only the owned interior is written back. The one-cell halo is read-only.
    for (std::size_t ly = 1; ly <= tile_h; ++ly) {
        for (std::size_t lx = 1; lx <= tile_w; ++lx) {
            const unsigned n =
                tile.at(lx - 1, ly - 1) + tile.at(lx, ly - 1) + tile.at(lx + 1, ly - 1) +
                tile.at(lx - 1, ly)     +                         tile.at(lx + 1, ly)     +
                tile.at(lx - 1, ly + 1) + tile.at(lx, ly + 1) + tile.at(lx + 1, ly + 1);
            const bool alive = tile.at(lx, ly) != 0;
            dst.at(x0 + lx - 1, y0 + ly - 1) =
                static_cast<std::uint8_t>(n == 3 || (alive && n == 2));
        }
    }
}

Grid four_partition_step(const Grid &src) {
    if (src.w % 2 != 0 || src.h % 2 != 0)
        throw std::invalid_argument("four-partition simulator requires even width and height");
    Grid dst(src.w, src.h);
    const std::size_t tw = src.w / 2, th = src.h / 2;
    const std::size_t x0[4] = {0, tw, 0, tw};
    const std::size_t y0[4] = {0, 0, th, th};
    std::vector<std::thread> workers;
    workers.reserve(4);
    for (unsigned p = 0; p < 4; ++p) {
        workers.emplace_back([&, p] { update_quadrant(src, dst, x0[p], y0[p], tw, th); });
    }
    for (auto &worker : workers) worker.join();
    return dst;
}

void require(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error("FAIL: " + message);
    std::cout << "PASS: " << message << '\n';
}

void compare_partition_generations(Grid seed, unsigned generations, const std::string &label) {
    Grid reference = seed;
    Grid partitioned = seed;
    for (unsigned gen = 1; gen <= generations; ++gen) {
        reference = scalar_step(reference);
        partitioned = four_partition_step(partitioned);
        require(reference.data == partitioned.data,
                label + " partition/scalar exact match at generation " + std::to_string(gen));
    }
}

void test_partition_edges() {
    // Put a glider directly across a vertical partition boundary at x=64.
    Grid vertical(128, 128);
    vertical.at(63, 30) = 1; vertical.at(64, 31) = 1;
    vertical.at(62, 32) = vertical.at(63, 32) = vertical.at(64, 32) = 1;
    compare_partition_generations(vertical, 24, "vertical seam glider");

    // Put a glider directly across a horizontal partition boundary at y=64.
    Grid horizontal(128, 128);
    horizontal.at(30, 63) = 1; horizontal.at(31, 64) = 1;
    horizontal.at(29, 65) = horizontal.at(30, 65) = horizontal.at(31, 65) = 1;
    compare_partition_generations(horizontal, 24, "horizontal seam glider");

    // Straddle the four-way partition corner at (64,64).
    Grid corner(128, 128);
    corner.at(63, 62) = 1; corner.at(64, 63) = 1;
    corner.at(62, 64) = corner.at(63, 64) = corner.at(64, 64) = 1;
    compare_partition_generations(corner, 24, "four-way corner glider");

    // Random dense and sparse grids exercise all halo cells and diagonal neighbours.
    for (const unsigned density_case : {1U, 2U}) {
        auto random = seeded_grid(128, 128, 0x4d46000U + density_case);
        if (density_case == 1) {
            for (std::size_t i = 0; i < random.data.size(); ++i)
                random.data[i] = static_cast<std::uint8_t>(random.data[i] && (i % 100 == 0));
        } else {
            // The second seeded case retains the full random density.
        }
        compare_partition_generations(random, 16, density_case == 1 ? "sparse seeded world" : "dense seeded world");
    }
}

void test_thread_equivalence() {
    const auto initial = seeded_grid(256, 192, 0x4d46504U);
    PackedGrid one = PackedGrid::pack(initial);
    PackedGrid two = one;
    PackedGrid four = one;
    PackedGrid one_next(initial.w, initial.h);
    PackedGrid two_next(initial.w, initial.h);
    PackedGrid four_next(initial.w, initial.h);

    PersistentRowPool pool_one(1, initial.h);
    PersistentRowPool pool_two(2, initial.h);
    PersistentRowPool pool_four(4, initial.h);

    for (unsigned gen = 1; gen <= 8; ++gen) {
        pool_one.step(one, one_next);
        pool_two.step(two, two_next);
        pool_four.step(four, four_next);
        std::swap(one, one_next);
        std::swap(two, two_next);
        std::swap(four, four_next);
        require(one.words == two.words,
                "persistent 1-thread equals 2-thread at generation " + std::to_string(gen));
        require(one.words == four.words,
                "persistent 1-thread equals 4-thread at generation " + std::to_string(gen));
    }
}

void benchmark_threads(bool quick)void benchmark_threads(bool quick) {
    // Large boards make each sample long enough to time reliably; no thread is
    // created inside the generation loop.
    const std::size_t size = quick ? 8192 : 16384;
    const unsigned generations = quick ? 8 : 16;
    const unsigned repeats = quick ? 3 : 5;
    const unsigned warmup_generations = 2;
    const auto initial = seeded_grid(size, size, 0x4d46504U);
    const auto packed = PackedGrid::pack(initial);

    PackedGrid reference = packed;
    PackedGrid reference_next(size, size);
    PersistentRowPool reference_pool(1, size);
    for (unsigned gen = 0; gen < generations; ++gen) {
        reference_pool.step(reference, reference_next);
        std::swap(reference, reference_next);
    }

    std::cout << "\\nPERSISTENT_THREAD_BENCHMARK,size=" << size << "x" << size
              << ",generations_per_sample=" << generations
              << ",warmup_generations=" << warmup_generations
              << ",repeats=" << repeats << "\\n";
    std::cout << "threads,median_Mcells_per_second,median_seconds,min_seconds,max_seconds,speedup,exact\\n";

    double baseline_seconds = 0.0;
    for (const unsigned threads : {1U, 2U, 4U}) {
        PersistentRowPool pool(threads, size);
        std::vector<double> samples;
        samples.reserve(repeats);
        bool exact_all = true;

        for (unsigned sample = 0; sample < repeats; ++sample) {
            // Untimed warm-up exercises the same code path and pool.
            auto warm_state = packed;
            PackedGrid warm_next(size, size);
            for (unsigned gen = 0; gen < warmup_generations; ++gen) {
                pool.step(warm_state, warm_next);
                std::swap(warm_state, warm_next);
            }

            auto state = packed;
            PackedGrid next(size, size);
            const auto start = Clock::now();
            for (unsigned gen = 0; gen < generations; ++gen) {
                pool.step(state, next);
                std::swap(state, next);
            }
            const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
            samples.push_back(seconds);
            exact_all = exact_all && (state.words == reference.words);
        }

        std::sort(samples.begin(), samples.end());
        const double median = samples[samples.size() / 2];
        const double minimum = samples.front();
        const double maximum = samples.back();
        if (threads == 1) baseline_seconds = median;
        const double updates = static_cast<double>(size) * size * generations;
        const double rate = updates / median / 1.0e6;
        const double speedup = baseline_seconds / median;

        std::cout << threads << ',' << std::fixed << std::setprecision(3)
                  << rate << ',' << std::setprecision(6) << median << ','
                  << minimum << ',' << maximum << ','
                  << std::setprecision(3) << speedup << ','
                  << (exact_all ? "true" : "false") << '\\n';
        require(exact_all, "persistent pool benchmark exact result for " +
                           std::to_string(threads) + " thread(s), all samples");
    }
}
} // namespace mf} // namespace mf

int main(int argc, char **argv) {
    try {
        bool quick = false, bench = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--quick") { quick = true; bench = true; }
            else if (arg == "--benchmark") bench = true;
            else if (arg == "--self-test") {}
            else if (arg == "--help") {
                std::cout << "Usage: conway_parallel_partition [--self-test] [--quick] [--benchmark]\n";
                return 0;
            } else throw std::invalid_argument("unknown argument: " + arg);
        }
        std::cout << "MatrixFlow Conway — threaded bit planes and four-partition halo validation\n";
        mf::test_thread_equivalence();
        mf::test_partition_edges();
        std::cout << "All threaded and partition-halo correctness tests passed.\n";
        if (bench) mf::benchmark_threads(quick);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}