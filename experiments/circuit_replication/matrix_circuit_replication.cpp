#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace mf_icrb {
using Clock = std::chrono::steady_clock;
constexpr std::size_t kLanesPerWord = 64;

// One structure represents 64 independent 4-bit ALU instances in bit-sliced form.
// Each uint64_t is one wire plane across 64 circuit instances.
struct alignas(64) CircuitWord {
    std::uint64_t a[4]{};
    std::uint64_t b[4]{};
    std::uint64_t op0{}; // opcode bit 0
    std::uint64_t op1{}; // opcode bit 1
    std::uint64_t y[4]{};
    std::uint64_t carry_out{};
};
static_assert(sizeof(CircuitWord) == 128, "CircuitWord should occupy two 64-byte cache lines");

struct AluResult {
    std::uint8_t value;
    std::uint8_t carry;
};

// Opcode: 00=ADD mod 16, 01=XOR, 10=AND, 11=OR.
AluResult scalar_alu(std::uint8_t a, std::uint8_t b, std::uint8_t op) {
    a &= 0x0f;
    b &= 0x0f;
    switch (op & 0x03) {
        case 0: {
            const unsigned sum = static_cast<unsigned>(a) + static_cast<unsigned>(b);
            return {static_cast<std::uint8_t>(sum & 0x0f), static_cast<std::uint8_t>((sum >> 4) & 1)};
        }
        case 1: return {static_cast<std::uint8_t>(a ^ b), 0};
        case 2: return {static_cast<std::uint8_t>(a & b), 0};
        default: return {static_cast<std::uint8_t>(a | b), 0};
    }
}

std::uint8_t extract_nibble(const std::uint64_t planes[4], std::size_t lane);

// MatrixFlow-style circuit mapping: the circuit topology is represented by
// bit-plane Boolean transforms. Every 64-bit operation evaluates 64 replicas
// of the same logical 4-bit ALU circuit in parallel.
void evaluate_alu_planes(const std::uint64_t a[4], const std::uint64_t b[4],
                         std::uint64_t op0, std::uint64_t op1,
                         std::uint64_t output[4], std::uint64_t *carry_out) {
    const std::uint64_t select_add = ~op0 & ~op1;
    const std::uint64_t select_xor =  op0 & ~op1;
    const std::uint64_t select_and = ~op0 &  op1;
    const std::uint64_t select_or  =  op0 &  op1;

    std::uint64_t carry = 0;
    for (unsigned bit = 0; bit < 4; ++bit) {
        const std::uint64_t propagate = a[bit] ^ b[bit];
        const std::uint64_t generate = a[bit] & b[bit];
        const std::uint64_t sum = propagate ^ carry;
        carry = generate | (propagate & carry);
        const std::uint64_t or_value = a[bit] | b[bit];
        output[bit] = (sum & select_add) |
                      (propagate & select_xor) |
                      (generate & select_and) |
                      (or_value & select_or);
    }
    *carry_out = carry & select_add;
}

void evaluate_word(CircuitWord &w) {
    evaluate_alu_planes(w.a, w.b, w.op0, w.op1, w.y, &w.carry_out);
}

// Two connected virtual ALUs: stage 1 consumes stage 0's 4-bit output and A.
// This tests circuit composition while retaining the same compact lane layout.
void evaluate_cascade_word(CircuitWord &w) {
    std::uint64_t stage0[4]{};
    std::uint64_t stage0_carry = 0;
    evaluate_alu_planes(w.a, w.b, w.op0, w.op1, stage0, &stage0_carry);
    evaluate_alu_planes(stage0, w.a, w.op0, w.op1, w.y, &w.carry_out);
}

// Conventional lane-by-lane implementation used as an independent throughput
// baseline as well as the correctness oracle. It writes the same bit-plane output.
void evaluate_word_scalar(CircuitWord &w) {
    std::uint64_t output[4]{};
    std::uint64_t carries = 0;
    for (std::size_t lane = 0; lane < kLanesPerWord; ++lane) {
        const auto a = extract_nibble(w.a, lane);
        const auto b = extract_nibble(w.b, lane);
        const auto op = static_cast<std::uint8_t>(((w.op0 >> lane) & 1ULL) |
                                                  (((w.op1 >> lane) & 1ULL) << 1));
        const auto result = scalar_alu(a, b, op);
        const auto mask = std::uint64_t{1} << lane;
        for (unsigned bit = 0; bit < 4; ++bit)
            if ((result.value >> bit) & 1U) output[bit] |= mask;
        if (result.carry) carries |= mask;
    }
    for (unsigned bit = 0; bit < 4; ++bit) w.y[bit] = output[bit];
    w.carry_out = carries;
}

std::uint64_t next_random(std::uint64_t &state) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

void populate_random(std::vector<CircuitWord> &words, std::uint64_t seed) {
    for (auto &word : words) {
        for (std::size_t lane = 0; lane < kLanesPerWord; ++lane) {
            const auto a = static_cast<std::uint8_t>(next_random(seed) & 0x0f);
            const auto b = static_cast<std::uint8_t>(next_random(seed) & 0x0f);
            const auto op = static_cast<std::uint8_t>(next_random(seed) & 0x03);
            const auto mask = std::uint64_t{1} << lane;
            for (unsigned bit = 0; bit < 4; ++bit) {
                if ((a >> bit) & 1U) word.a[bit] |= mask;
                if ((b >> bit) & 1U) word.b[bit] |= mask;
            }
            if (op & 1U) word.op0 |= mask;
            if (op & 2U) word.op1 |= mask;
        }
    }
}

std::uint8_t extract_nibble(const std::uint64_t planes[4], std::size_t lane) {
    std::uint8_t value = 0;
    for (unsigned bit = 0; bit < 4; ++bit)
        value |= static_cast<std::uint8_t>(((planes[bit] >> lane) & 1ULL) << bit);
    return value;
}

std::uint8_t extract_opcode(const CircuitWord &word, std::size_t lane) {
    return static_cast<std::uint8_t>(((word.op0 >> lane) & 1ULL) |
                                    (((word.op1 >> lane) & 1ULL) << 1));
}

void require(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error("FAIL: " + message);
}

void verify_words(const std::vector<CircuitWord> &words, const std::string &label) {
    for (std::size_t index = 0; index < words.size(); ++index) {
        const auto &word = words[index];
        for (std::size_t lane = 0; lane < kLanesPerWord; ++lane) {
            const auto a = extract_nibble(word.a, lane);
            const auto b = extract_nibble(word.b, lane);
            const auto op = extract_opcode(word, lane);
            const auto expected = scalar_alu(a, b, op);
            const auto actual = extract_nibble(word.y, lane);
            const auto actual_carry = static_cast<std::uint8_t>((word.carry_out >> lane) & 1ULL);
            if (actual != expected.value || actual_carry != expected.carry) {
                throw std::runtime_error("FAIL: " + label + " result mismatch at word " +
                                         std::to_string(index) + ", lane " + std::to_string(lane));
            }
        }
    }
}

void verify_cascade_words(const std::vector<CircuitWord> &words, const std::string &label) {
    for (std::size_t index = 0; index < words.size(); ++index) {
        const auto &word = words[index];
        for (std::size_t lane = 0; lane < kLanesPerWord; ++lane) {
            const auto a = extract_nibble(word.a, lane);
            const auto b = extract_nibble(word.b, lane);
            const auto op = extract_opcode(word, lane);
            const auto stage0 = scalar_alu(a, b, op);
            const auto expected = scalar_alu(stage0.value, a, op);
            const auto actual = extract_nibble(word.y, lane);
            const auto actual_carry = static_cast<std::uint8_t>((word.carry_out >> lane) & 1ULL);
            if (actual != expected.value || actual_carry != expected.carry) {
                throw std::runtime_error("FAIL: " + label + " mismatch at word " +
                                         std::to_string(index) + ", lane " + std::to_string(lane));
            }
        }
    }
}

CircuitWord encode_cases(const std::array<std::uint8_t, 64> &a,
                         const std::array<std::uint8_t, 64> &b,
                         const std::array<std::uint8_t, 64> &op) {
    CircuitWord word{};
    for (std::size_t lane = 0; lane < kLanesPerWord; ++lane) {
        const auto mask = std::uint64_t{1} << lane;
        for (unsigned bit = 0; bit < 4; ++bit) {
            if ((a[lane] >> bit) & 1U) word.a[bit] |= mask;
            if ((b[lane] >> bit) & 1U) word.b[bit] |= mask;
        }
        if (op[lane] & 1U) word.op0 |= mask;
        if (op[lane] & 2U) word.op1 |= mask;
    }
    return word;
}

void self_test() {
    // Exhaustively cover every input pair and all four ALU operations.
    std::vector<CircuitWord> exhaustive;
    std::array<std::uint8_t, 64> lane_a{}, lane_b{}, lane_op{};
    unsigned fill = 0;
    for (unsigned op = 0; op < 4; ++op) {
        for (unsigned a = 0; a < 16; ++a) {
            for (unsigned b = 0; b < 16; ++b) {
                // Build 64-lane words from the complete 1,024-case truth table.
                lane_a[fill] = static_cast<std::uint8_t>(a);
                lane_b[fill] = static_cast<std::uint8_t>(b);
                lane_op[fill] = static_cast<std::uint8_t>(op);
                ++fill;
                if (fill == 64) {
                    exhaustive.push_back(encode_cases(lane_a, lane_b, lane_op));
                    fill = 0;
                }
            }
        }
    }
    for (auto &word : exhaustive) evaluate_word(word);
    verify_words(exhaustive, "exhaustive truth table");
    require(exhaustive.size() == 16, "exhaustive test contains 1,024 ALU cases");
    for (auto &word : exhaustive) evaluate_cascade_word(word);
    verify_cascade_words(exhaustive, "exhaustive two-stage ALU cascade");

    // Randomized packed circuits test arbitrary bit-plane combinations.
    std::vector<CircuitWord> random_words(1024);
    populate_random(random_words, 0x4d465f49435242ULL);
    for (auto &word : random_words) evaluate_word(word);
    verify_words(random_words, "seeded randomized circuits");
    for (auto &word : random_words) evaluate_cascade_word(word);
    verify_cascade_words(random_words, "seeded two-stage ALU cascade");

    std::cout << "PASS: exhaustive 4-bit ALU truth table (1,024 cases)\n";
    std::cout << "PASS: seeded randomized matrix-circuit lanes (65,536 cases)\n";
    std::cout << "PASS: bit-sliced outputs exactly match scalar reference\n";
    std::cout << "PASS: two-stage ALU-to-ALU cascade matches scalar reference\n";
}

std::uint64_t checksum(const std::vector<CircuitWord> &words) {
    std::uint64_t value = 0x9e3779b97f4a7c15ULL;
    for (const auto &word : words) {
        for (auto plane : word.y) {
            value ^= plane + 0x9e3779b97f4a7c15ULL + (value << 6) + (value >> 2);
        }
        value ^= word.carry_out + 0x517cc1b727220a95ULL + (value << 6) + (value >> 2);
    }
    return value;
}

double elapsed_seconds(Clock::time_point start, Clock::time_point stop) {
    return std::chrono::duration<double>(stop - start).count();
}

void benchmark(bool quick, const std::string &output_path) {
    const std::vector<unsigned> sizes_mib = quick
        ? std::vector<unsigned>{1, 4, 16, 32}
        : std::vector<unsigned>{16, 64, 128, 256, 384, 448, 480, 512};
    const unsigned repeats = quick ? 3 : 5;
    const unsigned passes_per_sample = quick ? 2 : 4;

    std::ofstream report(output_path);
    if (!report) throw std::runtime_error("cannot open report output: " + output_path);

    report << "{\n  \"schema\": \"matrixflow.icrb.v1\",\n"
           << "  \"encoding\": \"64-way bit-sliced 4-bit ALU replicas\",\n"
           << "  \"opcode\": {\"0\":\"ADD mod 16\",\"1\":\"XOR\",\"2\":\"AND\",\"3\":\"OR\"},\n"
           << "  \"circuit_word_bytes\": " << sizeof(CircuitWord) << ",\n"
           << "  \"lanes_per_word\": " << kLanesPerWord << ",\n"
           << "  \"results\": [\n";

    std::cout << "MatrixFlow Integrated Circuit Replication Benchmark (ICRB)\n"
              << "Representation: 64 independent 4-bit ALUs per bit-sliced matrix word\n"
              << "Working set includes packed input planes, opcode planes, output planes and add carry.\n";

    bool first = true;
    for (const auto mib : sizes_mib) {
        const std::size_t target_bytes = static_cast<std::size_t>(mib) * 1024 * 1024;
        const std::size_t count = target_bytes / sizeof(CircuitWord);
        if (count == 0) throw std::runtime_error("working set too small");
        std::vector<CircuitWord> words(count);
        populate_random(words, 0x4d465f49435242ULL + mib);

        // Warm-up: evaluate once before any timed sample.
        for (auto &word : words) evaluate_word(word);
        verify_words(words, "warm-up working set");

        std::vector<double> bit_sliced_times;
        std::vector<double> scalar_times;
        bit_sliced_times.reserve(repeats);
        scalar_times.reserve(repeats);
        for (unsigned repeat = 0; repeat < repeats; ++repeat) {
            // Alternate execution order so neither implementation always inherits
            // the other implementation's cache warming.
            if ((repeat & 1U) == 0) {
                auto start = Clock::now();
                for (unsigned pass = 0; pass < passes_per_sample; ++pass)
                    for (auto &word : words) evaluate_word(word);
                auto stop = Clock::now();
                bit_sliced_times.push_back(elapsed_seconds(start, stop));

                start = Clock::now();
                for (unsigned pass = 0; pass < passes_per_sample; ++pass)
                    for (auto &word : words) evaluate_word_scalar(word);
                stop = Clock::now();
                scalar_times.push_back(elapsed_seconds(start, stop));
            } else {
                auto start = Clock::now();
                for (unsigned pass = 0; pass < passes_per_sample; ++pass)
                    for (auto &word : words) evaluate_word_scalar(word);
                auto stop = Clock::now();
                scalar_times.push_back(elapsed_seconds(start, stop));

                start = Clock::now();
                for (unsigned pass = 0; pass < passes_per_sample; ++pass)
                    for (auto &word : words) evaluate_word(word);
                stop = Clock::now();
                bit_sliced_times.push_back(elapsed_seconds(start, stop));
            }
        }

        // Verify the complete scalar output set against the independently computed
        // expected result. Then re-run the bit-sliced kernel and verify it as well.
        verify_words(words, "scalar baseline working set");
        for (auto &word : words) evaluate_word(word);
        verify_words(words, "bit-sliced working set");
        const auto final_checksum = checksum(words);
        std::sort(bit_sliced_times.begin(), bit_sliced_times.end());
        std::sort(scalar_times.begin(), scalar_times.end());
        const double bit_median = bit_sliced_times[bit_sliced_times.size() / 2];
        const double scalar_median = scalar_times[scalar_times.size() / 2];
        const double actual_bytes = static_cast<double>(count) * sizeof(CircuitWord);
        const double circuits = static_cast<double>(count) * kLanesPerWord;
        const double evals = circuits * passes_per_sample;
        const double bit_rate = evals / bit_median;
        const double scalar_rate = evals / scalar_median;
        const double speedup = scalar_median / bit_median;

        std::cout << "working_set_mib=" << mib
                  << " actual_bytes=" << static_cast<std::uint64_t>(actual_bytes)
                  << " circuit_instances=" << static_cast<std::uint64_t>(circuits)
                  << " bit_sliced_median_seconds=" << std::fixed << std::setprecision(6) << bit_median
                  << " scalar_median_seconds=" << scalar_median
                  << " bit_sliced_evaluations_per_second=" << std::setprecision(3) << bit_rate
                  << " scalar_evaluations_per_second=" << scalar_rate
                  << " speedup=" << speedup
                  << " checksum=" << final_checksum << " exact=true\n";

        if (!first) report << ",\n";
        first = false;
        report << "    {\"target_mib\":" << mib
               << ",\"actual_bytes\":" << static_cast<std::uint64_t>(actual_bytes)
               << ",\"circuit_instances\":" << static_cast<std::uint64_t>(circuits)
               << ",\"passes_per_sample\":" << passes_per_sample
               << ",\"repeats\":" << repeats
               << ",\"bit_sliced_median_seconds\":" << std::setprecision(9) << bit_median
               << ",\"scalar_median_seconds\":" << scalar_median
               << ",\"bit_sliced_evaluations_per_second\":" << std::setprecision(3) << bit_rate
               << ",\"scalar_evaluations_per_second\":" << scalar_rate
               << ",\"speedup\":" << speedup
               << ",\"checksum\":" << final_checksum
               << ",\"exact\":true}";
    }
    report << "\n  ],\n  \"interpretation\": \"Software-emulated bit-sliced logical circuits. Working-set size is not proof of L3 residency. No physical silicon replication or distributed speedup is claimed.\"\n}\n";
    std::cout << "Report written to " << output_path << "\n";
}
} // namespace mf_icrb

int main(int argc, char **argv) {
    try {
        bool quick = false;
        bool full = false;
        bool run_benchmark = false;
        std::string output = "matrixflow-icrb-report.json";
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--self-test") {}
            else if (arg == "--quick") { quick = true; run_benchmark = true; }
            else if (arg == "--full") { full = true; run_benchmark = true; }
            else if (arg == "--output" && i + 1 < argc) output = argv[++i];
            else if (arg == "--help") {
                std::cout << "Usage: matrix_circuit_replication [--self-test] [--quick|--full] [--output FILE]\n";
                return 0;
            } else throw std::invalid_argument("unknown argument: " + arg);
        }
        mf_icrb::self_test();
        if (run_benchmark) mf_icrb::benchmark(quick && !full, output);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
