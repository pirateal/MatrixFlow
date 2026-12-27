#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mf_feedback {
using Clock = std::chrono::steady_clock;
constexpr std::size_t kLanes = 64;
constexpr unsigned kTicks = 16;

struct alignas(64) FeedbackWord {
    std::uint64_t b[4]{}, c[4]{};
    std::uint64_t op0[2]{}, src0[2]{}, dst0[2]{};
    std::uint64_t op1[2]{}, src1[2]{}, dst1[2]{};
    std::uint64_t registers[4][4]{};
    std::uint64_t output0[4]{}, output1[4]{};
    std::uint64_t carry0{}, carry1{};
};
static_assert(sizeof(FeedbackWord) == 384,
              "FeedbackWord must occupy six cache lines");

struct Result { std::uint8_t value{}, carry{}; };

Result scalar_alu(std::uint8_t a, std::uint8_t b, std::uint8_t opcode) {
    a &= 15;
    b &= 15;
    switch (opcode & 3) {
        case 0: {
            const unsigned sum = static_cast<unsigned>(a) + b;
            return {static_cast<std::uint8_t>(sum & 15),
                    static_cast<std::uint8_t>((sum >> 4) & 1)};
        }
        case 1: return {static_cast<std::uint8_t>(a ^ b), 0};
        case 2: return {static_cast<std::uint8_t>(a & b), 0};
        default: return {static_cast<std::uint8_t>(a | b), 0};
    }
}

void bit_sliced_alu(const std::uint64_t lhs[4], const std::uint64_t rhs[4],
                    std::uint64_t op0, std::uint64_t op1,
                    std::uint64_t output[4], std::uint64_t &carry_out) {
    const auto add = ~op0 & ~op1;
    const auto bit_xor = op0 & ~op1;
    const auto bit_and = ~op0 & op1;
    const auto bit_or = op0 & op1;
    std::uint64_t carry = 0;
    for (unsigned bit = 0; bit < 4; ++bit) {
        const auto propagate = lhs[bit] ^ rhs[bit];
        const auto generate = lhs[bit] & rhs[bit];
        const auto sum = propagate ^ carry;
        carry = generate | (propagate & carry);
        output[bit] = (sum & add) |
                      (propagate & bit_xor) |
                      (generate & bit_and) |
                      ((lhs[bit] | rhs[bit]) & bit_or);
    }
    carry_out = carry & add;
}

void read_register(const std::uint64_t bank[4][4],
                   const std::uint64_t selector[2],
                   std::uint64_t value[4]) {
    for (unsigned bit = 0; bit < 4; ++bit) value[bit] = 0;
    for (unsigned reg = 0; reg < 4; ++reg) {
        const auto selected =
            ((reg & 1U) ? selector[0] : ~selector[0]) &
            ((reg & 2U) ? selector[1] : ~selector[1]);
        for (unsigned bit = 0; bit < 4; ++bit)
            value[bit] |= bank[reg][bit] & selected;
    }
}

void write_register(std::uint64_t bank[4][4],
                    const std::uint64_t selector[2],
                    const std::uint64_t value[4]) {
    for (unsigned reg = 0; reg < 4; ++reg) {
        const auto selected =
            ((reg & 1U) ? selector[0] : ~selector[0]) &
            ((reg & 2U) ? selector[1] : ~selector[1]);
        const auto preserve = ~selected;
        for (unsigned bit = 0; bit < 4; ++bit)
            bank[reg][bit] = (bank[reg][bit] & preserve) |
                             (value[bit] & selected);
    }
}

void evaluate_bit_sliced(FeedbackWord &w) {
    std::uint64_t input0[4]{};
    std::uint64_t input1[4]{};

    // Tick ordering is deterministic:
    // read old state -> ALU0 -> write dst0 -> read updated state -> ALU1 -> write dst1.
    read_register(w.registers, w.src0, input0);
    bit_sliced_alu(input0, w.b, w.op0[0], w.op0[1],
                   w.output0, w.carry0);
    write_register(w.registers, w.dst0, w.output0);

    // Stage 1 sees stage-0's write when src1 == dst0.
    read_register(w.registers, w.src1, input1);
    bit_sliced_alu(input1, w.c, w.op1[0], w.op1[1],
                   w.output1, w.carry1);
    // Stage 1 writes last; if dst1 == dst0, stage 1 wins this tick.
    write_register(w.registers, w.dst1, w.output1);
}

std::uint8_t unpack_nibble(const std::uint64_t planes[4], std::size_t lane) {
    std::uint8_t value = 0;
    for (unsigned bit = 0; bit < 4; ++bit)
        value |= static_cast<std::uint8_t>(((planes[bit] >> lane) & 1ULL) << bit);
    return value;
}

std::uint8_t unpack_pair(const std::uint64_t planes[2], std::size_t lane) {
    return static_cast<std::uint8_t>(((planes[0] >> lane) & 1ULL) |
                                    (((planes[1] >> lane) & 1ULL) << 1));
}

void evaluate_scalar(FeedbackWord &w) {
    std::uint64_t output0[4]{}, output1[4]{};
    std::uint64_t registers[4][4]{};
    std::uint64_t carry0 = 0, carry1 = 0;

    for (std::size_t lane = 0; lane < kLanes; ++lane) {
        std::array<std::uint8_t, 4> bank{};
        for (unsigned reg = 0; reg < 4; ++reg)
            bank[reg] = unpack_nibble(w.registers[reg], lane);

        const auto first = scalar_alu(
            bank[unpack_pair(w.src0, lane)],
            unpack_nibble(w.b, lane),
            unpack_pair(w.op0, lane));
        bank[unpack_pair(w.dst0, lane)] = first.value;

        const auto second = scalar_alu(
            bank[unpack_pair(w.src1, lane)],
            unpack_nibble(w.c, lane),
            unpack_pair(w.op1, lane));
        bank[unpack_pair(w.dst1, lane)] = second.value;

        const auto mask = std::uint64_t{1} << lane;
        for (unsigned bit = 0; bit < 4; ++bit) {
            if ((first.value >> bit) & 1U) output0[bit] |= mask;
            if ((second.value >> bit) & 1U) output1[bit] |= mask;
        }
        if (first.carry) carry0 |= mask;
        if (second.carry) carry1 |= mask;
        for (unsigned reg = 0; reg < 4; ++reg)
            for (unsigned bit = 0; bit < 4; ++bit)
                if ((bank[reg] >> bit) & 1U) registers[reg][bit] |= mask;
    }

    for (unsigned bit = 0; bit < 4; ++bit) {
        w.output0[bit] = output0[bit];
        w.output1[bit] = output1[bit];
        for (unsigned reg = 0; reg < 4; ++reg)
            w.registers[reg][bit] = registers[reg][bit];
    }
    w.carry0 = carry0;
    w.carry1 = carry1;
}

std::uint64_t next_random(std::uint64_t &state) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

void set_nibble(std::uint64_t planes[4], std::size_t lane, std::uint8_t value) {
    const auto mask = std::uint64_t{1} << lane;
    for (unsigned bit = 0; bit < 4; ++bit)
        if ((value >> bit) & 1U) planes[bit] |= mask;
}

void set_pair(std::uint64_t planes[2], std::size_t lane, std::uint8_t value) {
    const auto mask = std::uint64_t{1} << lane;
    if (value & 1U) planes[0] |= mask;
    if (value & 2U) planes[1] |= mask;
}

void populate(FeedbackWord &w, std::uint64_t &seed,
              std::uint64_t lane_base = 0, bool selector_sweep = false) {
    for (std::size_t lane = 0; lane < kLanes; ++lane) {
        const auto index = lane_base + lane;
        const auto b = static_cast<std::uint8_t>(next_random(seed) & 15);
        const auto c = static_cast<std::uint8_t>(next_random(seed) & 15);
        std::uint8_t op0, op1, src0, dst0, src1, dst1;
        if (selector_sweep) {
            // Exhaust all 4^4 selector combinations over four packed words.
            dst0 = static_cast<std::uint8_t>(index & 3U);
            src0 = static_cast<std::uint8_t>((index >> 2) & 3U);
            dst1 = static_cast<std::uint8_t>((index >> 4) & 3U);
            src1 = static_cast<std::uint8_t>((index >> 6) & 3U);
            op0 = static_cast<std::uint8_t>(index & 3U);
            op1 = static_cast<std::uint8_t>((index >> 2) & 3U);
        } else {
            op0 = static_cast<std::uint8_t>(next_random(seed) & 3);
            op1 = static_cast<std::uint8_t>(next_random(seed) & 3);
            src0 = static_cast<std::uint8_t>(next_random(seed) & 3);
            dst0 = static_cast<std::uint8_t>(next_random(seed) & 3);
            src1 = static_cast<std::uint8_t>(next_random(seed) & 3);
            dst1 = static_cast<std::uint8_t>(next_random(seed) & 3);
        }
        set_nibble(w.b, lane, b);
        set_nibble(w.c, lane, c);
        set_pair(w.op0, lane, op0);
        set_pair(w.op1, lane, op1);
        set_pair(w.src0, lane, src0);
        set_pair(w.dst0, lane, dst0);
        set_pair(w.src1, lane, src1);
        set_pair(w.dst1, lane, dst1);
        for (unsigned reg = 0; reg < 4; ++reg)
            set_nibble(w.registers[reg], lane,
                       static_cast<std::uint8_t>(next_random(seed) & 15));
    }
}

void populate_all(std::vector<FeedbackWord> &words, std::uint64_t seed,
                  bool selector_sweep = false) {
    std::fill(words.begin(), words.end(), FeedbackWord{});
    for (std::size_t i = 0; i < words.size(); ++i)
        populate(words[i], seed, i * kLanes, selector_sweep);
}

void require(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error("FAIL: " + message);
}

void require_equal(const FeedbackWord &a, const FeedbackWord &b,
                   const std::string &label) {
    for (unsigned bit = 0; bit < 4; ++bit) {
        require(a.b[bit] == b.b[bit], label + ": B input");
        require(a.c[bit] == b.c[bit], label + ": C input");
        require(a.output0[bit] == b.output0[bit], label + ": stage-0 output");
        require(a.output1[bit] == b.output1[bit], label + ": stage-1 output");
        for (unsigned reg = 0; reg < 4; ++reg)
            require(a.registers[reg][bit] == b.registers[reg][bit],
                    label + ": register state");
    }
    for (unsigned bit = 0; bit < 2; ++bit) {
        require(a.op0[bit] == b.op0[bit], label + ": opcode 0");
        require(a.src0[bit] == b.src0[bit], label + ": source 0");
        require(a.dst0[bit] == b.dst0[bit], label + ": destination 0");
        require(a.op1[bit] == b.op1[bit], label + ": opcode 1");
        require(a.src1[bit] == b.src1[bit], label + ": source 1");
        require(a.dst1[bit] == b.dst1[bit], label + ": destination 1");
    }
    require(a.carry0 == b.carry0, label + ": carry 0");
    require(a.carry1 == b.carry1, label + ": carry 1");
}

void compare_vectors(const std::vector<FeedbackWord> &a,
                     const std::vector<FeedbackWord> &b,
                     const std::string &label) {
    require(a.size() == b.size(), label + ": vector size");
    for (std::size_t i = 0; i < a.size(); ++i)
        require_equal(a[i], b[i], label);
}

void self_test() {
    std::vector<FeedbackWord> selector_tests(4);
    populate_all(selector_tests, 0x4d465f53454c4543ULL, true);
    auto selector_scalar = selector_tests;
    for (auto &word : selector_tests) evaluate_bit_sliced(word);
    for (auto &word : selector_scalar) evaluate_scalar(word);
    compare_vectors(selector_tests, selector_scalar,
                    "all register selector combinations");
    std::cout << "PASS: all 256 source/destination selector combinations across both stages\n";
    std::cout << "PASS: all 16 opcode pairs and stage write-conflict cases in selector sweep\n";

    std::vector<FeedbackWord> bit_sliced(1024);
    populate_all(bit_sliced, 0x4d465f4645454442ULL);
    auto scalar = bit_sliced;

    for (unsigned tick = 0; tick < 32; ++tick) {
        for (auto &word : bit_sliced) evaluate_bit_sliced(word);
        for (auto &word : scalar) evaluate_scalar(word);
        compare_vectors(bit_sliced, scalar,
                        "multi-cycle feedback tick " + std::to_string(tick));
    }
    std::cout << "PASS: 65,536 randomized circuits over 32 recurrent state ticks\n";
    std::cout << "PASS: all register planes, stage outputs and carry planes match scalar reference each tick\n";
}

std::uint64_t checksum(const std::vector<FeedbackWord> &words) {
    std::uint64_t hash = 0x9e3779b97f4a7c15ULL;
    auto mix = [&hash](std::uint64_t value) {
        hash ^= value + 0x517cc1b727220a95ULL + (hash << 6) + (hash >> 2);
    };
    for (const auto &word : words) {
        for (const auto &reg : word.registers)
            for (auto plane : reg) mix(plane);
        for (auto plane : word.output0) mix(plane);
        for (auto plane : word.output1) mix(plane);
        mix(word.carry0);
        mix(word.carry1);
    }
    return hash;
}

double seconds(Clock::time_point start, Clock::time_point stop) {
    return std::chrono::duration<double>(stop - start).count();
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

void benchmark(bool quick, const std::string &output_path) {
    const std::vector<unsigned> sizes_mib = quick
        ? std::vector<unsigned>{1, 4, 16, 32}
        : std::vector<unsigned>{16, 64, 128, 256, 384, 448, 480, 512};
    const unsigned repeats = quick ? 3 : 5;
    std::ofstream report(output_path);
    if (!report) throw std::runtime_error("cannot open report output: " + output_path);
    report << "{\n  \"schema\": \"matrixflow.feedback.v1\",\n"
           << "  \"topology\": \"ALU0 -> four-register bank -> ALU1 -> four-register bank feedback\",\n"
           << "  \"lanes_per_word\": " << kLanes << ",\n"
           << "  \"feedback_ticks_per_sample\": " << kTicks << ",\n"
           << "  \"feedback_word_bytes\": " << sizeof(FeedbackWord) << ",\n"
           << "  \"results\": [\n";

    bool first_result = true;
    for (const auto mib : sizes_mib) {
        const std::size_t target_bytes = static_cast<std::size_t>(mib) * 1024 * 1024;
        const std::size_t count = target_bytes / sizeof(FeedbackWord);
        if (count == 0) throw std::runtime_error("feedback working set too small");
        const auto actual_bytes = count * sizeof(FeedbackWord);
        const auto instances = count * kLanes;
        std::vector<FeedbackWord> words(count);
        const std::uint64_t seed = 0x4d465f4645454442ULL + mib;

        populate_all(words, seed);
        for (unsigned tick = 0; tick < 2; ++tick)
            for (auto &word : words) evaluate_bit_sliced(word);

        std::vector<double> bit_times, scalar_times;
        bit_times.reserve(repeats);
        scalar_times.reserve(repeats);
        for (unsigned repeat = 0; repeat < repeats; ++repeat) {
            auto run = [&](bool use_bit_sliced) {
                populate_all(words, seed);
                const auto start = Clock::now();
                for (unsigned tick = 0; tick < kTicks; ++tick)
                    for (auto &word : words) {
                        if (use_bit_sliced) evaluate_bit_sliced(word);
                        else evaluate_scalar(word);
                    }
                return seconds(start, Clock::now());
            };
            if ((repeat & 1U) == 0) {
                bit_times.push_back(run(true));
                scalar_times.push_back(run(false));
            } else {
                scalar_times.push_back(run(false));
                bit_times.push_back(run(true));
            }
        }

        const double bit_median = median(bit_times);
        const double scalar_median = median(scalar_times);
        const double circuit_ticks = static_cast<double>(instances) * kTicks;
        const double bit_rate = circuit_ticks / bit_median;
        const double scalar_rate = circuit_ticks / scalar_median;
        const double speedup = scalar_median / bit_median;

        populate_all(words, seed);
        for (unsigned tick = 0; tick < kTicks; ++tick)
            for (auto &word : words) evaluate_scalar(word);
        const auto scalar_hash = checksum(words);
        populate_all(words, seed);
        for (unsigned tick = 0; tick < kTicks; ++tick)
            for (auto &word : words) evaluate_bit_sliced(word);
        const auto bit_hash = checksum(words);
        require(scalar_hash == bit_hash,
                "feedback scalar/bit-sliced checksums differ");

        std::cout << "feedback_working_set_mib=" << mib
                  << " actual_bytes=" << actual_bytes
                  << " circuit_instances=" << instances
                  << " ticks=" << kTicks
                  << " bit_sliced_median_seconds=" << std::fixed
                  << std::setprecision(6) << bit_median
                  << " scalar_median_seconds=" << scalar_median
                  << " bit_sliced_circuit_ticks_per_second=" << std::setprecision(3)
                  << bit_rate
                  << " scalar_circuit_ticks_per_second=" << scalar_rate
                  << " speedup=" << speedup
                  << " checksum=" << bit_hash << " exact=true\n";

        if (!first_result) report << ",\n";
        first_result = false;
        report << "    {\"target_mib\":" << mib
               << ",\"actual_bytes\":" << actual_bytes
               << ",\"circuit_instances\":" << instances
               << ",\"ticks_per_sample\":" << kTicks
               << ",\"repeats\":" << repeats
               << ",\"bit_sliced_median_seconds\":" << std::setprecision(9)
               << bit_median
               << ",\"scalar_median_seconds\":" << scalar_median
               << ",\"bit_sliced_circuit_ticks_per_second\":" << std::setprecision(3)
               << bit_rate
               << ",\"scalar_circuit_ticks_per_second\":" << scalar_rate
               << ",\"speedup\":" << speedup
               << ",\"checksum\":" << bit_hash
               << ",\"exact\":true}";
    }
    report << "\n  ],\n  \"interpretation\": \"Software-emulated recurrent circuit population. The measured working set is an allocation size, not proof of cache residency or physical silicon replication.\\"\n}\n";
    std::cout << "Feedback benchmark report written to " << output_path << "\n";
}

} // namespace mf_feedback

int main(int argc, char **argv) {
    try {
        bool quick = false, full = false, run_benchmark = false;
        std::string output = "matrixflow-feedback-report.json";
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--self-test") {}
            else if (arg == "--quick") { quick = true; run_benchmark = true; }
            else if (arg == "--full") { full = true; run_benchmark = true; }
            else if (arg == "--output" && i + 1 < argc) output = argv[++i];
            else if (arg == "--help") {
                std::cout << "Usage: matrix_feedback_benchmark [--self-test] [--quick|--full] [--output FILE]\n";
                return 0;
            } else throw std::invalid_argument("unknown argument: " + arg);
        }
        mf_feedback::self_test();
        if (run_benchmark) mf_feedback::benchmark(quick && !full, output);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
