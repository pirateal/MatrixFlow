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

namespace mf_pipeline {
using Clock = std::chrono::steady_clock;
constexpr std::size_t kLanes = 64;

struct alignas(64) PipelineWord {
    std::uint64_t a[4]{}, b[4]{}, c[4]{};
    std::uint64_t op0[2]{}, op1[2]{};
    std::uint64_t dst[2]{}, src[2]{};
    std::uint64_t registers[4][4]{};
    std::uint64_t stage0_y[4]{}, output[4]{};
    std::uint64_t carry0{}, carry1{};
};
static_assert(sizeof(PipelineWord) == 384, "PipelineWord must occupy six cache lines");

struct Result { std::uint8_t value{}, carry{}; };

Result scalar_alu(std::uint8_t a, std::uint8_t b, std::uint8_t opcode) {
    a &= 15; b &= 15;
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
                    std::uint64_t opcode0, std::uint64_t opcode1,
                    std::uint64_t output[4], std::uint64_t &carry_out) {
    const auto add = ~opcode0 & ~opcode1;
    const auto bit_xor = opcode0 & ~opcode1;
    const auto bit_and = ~opcode0 & opcode1;
    const auto bit_or = opcode0 & opcode1;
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

void evaluate_bit_sliced(PipelineWord &w) {
    // Stage 0: ALU computes a 4-bit value independently in each lane.
    bit_sliced_alu(w.a, w.b, w.op0[0], w.op0[1], w.stage0_y, w.carry0);

    // Register-bank write: each lane selects one of four 4-bit registers.
    for (unsigned reg = 0; reg < 4; ++reg) {
        const auto selected =
            ((reg & 1U) ? w.dst[0] : ~w.dst[0]) &
            ((reg & 2U) ? w.dst[1] : ~w.dst[1]);
        const auto preserve = ~selected;
        for (unsigned bit = 0; bit < 4; ++bit)
            w.registers[reg][bit] =
                (w.registers[reg][bit] & preserve) | (w.stage0_y[bit] & selected);
    }

    // Register-bank read occurs after the write: dst==src has write-through semantics.
    std::uint64_t selected_value[4]{};
    for (unsigned reg = 0; reg < 4; ++reg) {
        const auto selected =
            ((reg & 1U) ? w.src[0] : ~w.src[0]) &
            ((reg & 2U) ? w.src[1] : ~w.src[1]);
        for (unsigned bit = 0; bit < 4; ++bit)
            selected_value[bit] |= w.registers[reg][bit] & selected;
    }

    // Stage 1: second ALU reads the selected register and independent C operand.
    bit_sliced_alu(selected_value, w.c, w.op1[0], w.op1[1], w.output, w.carry1);
}

void evaluate_scalar(PipelineWord &w) {
    std::uint64_t stage0[4]{}, output[4]{}, registers[4][4]{};
    std::uint64_t carry0 = 0, carry1 = 0;

    for (std::size_t lane = 0; lane < kLanes; ++lane) {
        const auto a = unpack_nibble(w.a, lane);
        const auto b = unpack_nibble(w.b, lane);
        const auto c = unpack_nibble(w.c, lane);
        const auto op0 = unpack_pair(w.op0, lane);
        const auto op1 = unpack_pair(w.op1, lane);
        const auto dst = unpack_pair(w.dst, lane);
        const auto src = unpack_pair(w.src, lane);

        std::array<std::uint8_t, 4> bank{};
        for (unsigned reg = 0; reg < 4; ++reg)
            bank[reg] = unpack_nibble(w.registers[reg], lane);

        const auto first = scalar_alu(a, b, op0);
        bank[dst] = first.value;
        const auto second = scalar_alu(bank[src], c, op1);

        const auto mask = std::uint64_t{1} << lane;
        for (unsigned bit = 0; bit < 4; ++bit) {
            if ((first.value >> bit) & 1U) stage0[bit] |= mask;
            if ((second.value >> bit) & 1U) output[bit] |= mask;
        }
        if (first.carry) carry0 |= mask;
        if (second.carry) carry1 |= mask;
        for (unsigned reg = 0; reg < 4; ++reg)
            for (unsigned bit = 0; bit < 4; ++bit)
                if ((bank[reg] >> bit) & 1U) registers[reg][bit] |= mask;
    }

    for (unsigned bit = 0; bit < 4; ++bit) {
        w.stage0_y[bit] = stage0[bit];
        w.output[bit] = output[bit];
        for (unsigned reg = 0; reg < 4; ++reg)
            w.registers[reg][bit] = registers[reg][bit];
    }
    w.carry0 = carry0;
    w.carry1 = carry1;
}

std::uint64_t next_random(std::uint64_t &state) {
    state ^= state << 13; state ^= state >> 7; state ^= state << 17;
    return state;
}

void populate(PipelineWord &w, std::uint64_t &seed, bool cover_all_selectors = false,
              std::size_t lane_base = 0) {
    for (std::size_t lane = 0; lane < kLanes; ++lane) {
        const auto mask = std::uint64_t{1} << lane;
        const auto a = static_cast<std::uint8_t>(next_random(seed) & 15);
        const auto b = static_cast<std::uint8_t>(next_random(seed) & 15);
        const auto c = static_cast<std::uint8_t>(next_random(seed) & 15);
        const auto op0 = static_cast<std::uint8_t>(next_random(seed) & 3);
        const auto op1 = static_cast<std::uint8_t>(next_random(seed) & 3);
        const auto dst = static_cast<std::uint8_t>(cover_all_selectors ? lane_base + lane : next_random(seed) & 3);
        const auto src = static_cast<std::uint8_t>(cover_all_selectors ? (lane_base + lane) / 4 : next_random(seed) & 3);
        for (unsigned bit = 0; bit < 4; ++bit) {
            if ((a >> bit) & 1U) w.a[bit] |= mask;
            if ((b >> bit) & 1U) w.b[bit] |= mask;
            if ((c >> bit) & 1U) w.c[bit] |= mask;
        }
        if (op0 & 1U) w.op0[0] |= mask;
        if (op0 & 2U) w.op0[1] |= mask;
        if (op1 & 1U) w.op1[0] |= mask;
        if (op1 & 2U) w.op1[1] |= mask;
        if (dst & 1U) w.dst[0] |= mask;
        if (dst & 2U) w.dst[1] |= mask;
        if (src & 1U) w.src[0] |= mask;
        if (src & 2U) w.src[1] |= mask;
        for (unsigned reg = 0; reg < 4; ++reg) {
            const auto value = static_cast<std::uint8_t>(next_random(seed) & 15);
            for (unsigned bit = 0; bit < 4; ++bit)
                if ((value >> bit) & 1U) w.registers[reg][bit] |= mask;
        }
    }
}

void populate_all(std::vector<PipelineWord> &words, std::uint64_t seed) {
    for (auto &word : words) populate(word, seed);
}

void require(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error("FAIL: " + message);
}

void verify(const std::vector<PipelineWord> &words, const std::string &label) {
    for (std::size_t index = 0; index < words.size(); ++index) {
        const auto &w = words[index];
        for (std::size_t lane = 0; lane < kLanes; ++lane) {
            const auto a = unpack_nibble(w.a, lane);
            const auto b = unpack_nibble(w.b, lane);
            const auto c = unpack_nibble(w.c, lane);
            const auto op0 = unpack_pair(w.op0, lane);
            const auto op1 = unpack_pair(w.op1, lane);
            const auto dst = unpack_pair(w.dst, lane);
            const auto src = unpack_pair(w.src, lane);
            std::array<std::uint8_t, 4> bank{};
            for (unsigned reg = 0; reg < 4; ++reg)
                bank[reg] = unpack_nibble(w.registers[reg], lane);

            const auto first = scalar_alu(a, b, op0);
            bank[dst] = first.value;
            const auto second = scalar_alu(bank[src], c, op1);
            require(unpack_nibble(w.stage0_y, lane) == first.value, label + ": stage-0 output");
            require(((w.carry0 >> lane) & 1ULL) == first.carry, label + ": stage-0 carry");
            require(unpack_nibble(w.output, lane) == second.value, label + ": stage-1 output");
            require(((w.carry1 >> lane) & 1ULL) == second.carry, label + ": stage-1 carry");
            for (unsigned reg = 0; reg < 4; ++reg)
                require(unpack_nibble(w.registers[reg], lane) == bank[reg],
                        label + ": register bank state");
        }
    }
}

void self_test() {
    // 16 selector pairs repeated across four groups, covering every dst/src combination.
    std::vector<PipelineWord> selector_tests(1);
    std::uint64_t seed = 0x4d465f524547424bULL;
    for (std::size_t lane = 0; lane < kLanes; ++lane) {
        const auto mask = std::uint64_t{1} << lane;
        const auto a = static_cast<std::uint8_t>(next_random(seed) & 15);
        const auto b = static_cast<std::uint8_t>(next_random(seed) & 15);
        const auto c = static_cast<std::uint8_t>(next_random(seed) & 15);
        const auto op0 = static_cast<std::uint8_t>(lane & 3);
        const auto op1 = static_cast<std::uint8_t>((lane >> 2) & 3);
        const auto dst = static_cast<std::uint8_t>(lane & 3);
        const auto src = static_cast<std::uint8_t>((lane >> 2) & 3);
        for (unsigned bit = 0; bit < 4; ++bit) {
            if ((a >> bit) & 1U) selector_tests[0].a[bit] |= mask;
            if ((b >> bit) & 1U) selector_tests[0].b[bit] |= mask;
            if ((c >> bit) & 1U) selector_tests[0].c[bit] |= mask;
        }
        if (op0 & 1U) selector_tests[0].op0[0] |= mask;
        if (op0 & 2U) selector_tests[0].op0[1] |= mask;
        if (op1 & 1U) selector_tests[0].op1[0] |= mask;
        if (op1 & 2U) selector_tests[0].op1[1] |= mask;
        if (dst & 1U) selector_tests[0].dst[0] |= mask;
        if (dst & 2U) selector_tests[0].dst[1] |= mask;
        if (src & 1U) selector_tests[0].src[0] |= mask;
        if (src & 2U) selector_tests[0].src[1] |= mask;
        for (unsigned reg = 0; reg < 4; ++reg) {
            const auto value = static_cast<std::uint8_t>(next_random(seed) & 15);
            for (unsigned bit = 0; bit < 4; ++bit)
                if ((value >> bit) & 1U) selector_tests[0].registers[reg][bit] |= mask;
        }
    }
    evaluate_bit_sliced(selector_tests[0]);
    verify(selector_tests, "selector/read-after-write coverage");

    std::vector<PipelineWord> random_tests(1024);
    populate_all(random_tests, 0x4d465f5049504555ULL);
    for (auto &word : random_tests) evaluate_bit_sliced(word);
    verify(random_tests, "seeded randomized ALU-register-ALU pipeline");

    std::cout << "PASS: all 16 register write/read selector combinations (64 lanes)\n";
    std::cout << "PASS: 65,536 randomized ALU-register-ALU pipeline lanes\n";
    std::cout << "PASS: distinct opcodes, both carry outputs and all register states match scalar reference\n";
}

std::uint64_t pipeline_checksum(const std::vector<PipelineWord> &words) {
    std::uint64_t hash = 0x9e3779b97f4a7c15ULL;
    auto mix = [&hash](std::uint64_t value) {
        hash ^= value + 0x517cc1b727220a95ULL + (hash << 6) + (hash >> 2);
    };
    for (const auto &word : words) {
        for (auto value : word.stage0_y) mix(value);
        for (auto value : word.output) mix(value);
        for (const auto &reg : word.registers)
            for (auto value : reg) mix(value);
        mix(word.carry0);
        mix(word.carry1);
    }
    return hash;
}

double duration_seconds(Clock::time_point start, Clock::time_point stop) {
    return std::chrono::duration<double>(stop - start).count();
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

void reset_and_populate(std::vector<PipelineWord> &words, std::uint64_t seed) {
    std::fill(words.begin(), words.end(), PipelineWord{});
    populate_all(words, seed);
}

void benchmark(bool quick, const std::string &output_path) {
    const std::vector<unsigned> sizes_mib = quick
        ? std::vector<unsigned>{1, 4, 16, 32}
        : std::vector<unsigned>{16, 64, 128, 256, 384, 448, 480, 512};
    const unsigned repeats = quick ? 3 : 5;
    const unsigned passes = quick ? 8 : 4;
    std::ofstream report(output_path);
    if (!report) throw std::runtime_error("cannot open report output: " + output_path);

    report << "{\n  \"schema\": \"matrixflow.pipeline.v1\",\n"
           << "  \"topology\": \"ALU0 -> 4x4-bit lane-local register bank -> ALU1\",\n"
           << "  \"lanes_per_word\": " << kLanes << ",\n"
           << "  \"pipeline_word_bytes\": " << sizeof(PipelineWord) << ",\n"
           << "  \"read_after_write\": \"stage-1 register read occurs after stage-0 write\",\n"
           << "  \"results\": [\n";

    bool first_result = true;
    for (const auto mib : sizes_mib) {
        const std::size_t target_bytes = static_cast<std::size_t>(mib) * 1024 * 1024;
        const std::size_t count = target_bytes / sizeof(PipelineWord);
        if (count == 0) throw std::runtime_error("pipeline working set too small");
        const auto actual_bytes = count * sizeof(PipelineWord);
        const auto circuit_instances = count * kLanes;
        std::vector<PipelineWord> words(count);
        const std::uint64_t seed = 0x4d465f5049504555ULL + mib;

        reset_and_populate(words, seed);
        for (auto &word : words) evaluate_bit_sliced(word);
        verify(words, "pipeline benchmark warm-up");

        std::vector<double> bit_times, scalar_times;
        bit_times.reserve(repeats);
        scalar_times.reserve(repeats);
        for (unsigned repeat = 0; repeat < repeats; ++repeat) {
            reset_and_populate(words, seed);
            if ((repeat & 1U) == 0) {
                auto start = Clock::now();
                for (unsigned pass = 0; pass < passes; ++pass)
                    for (auto &word : words) evaluate_bit_sliced(word);
                auto stop = Clock::now();
                bit_times.push_back(duration_seconds(start, stop));

                reset_and_populate(words, seed);
                start = Clock::now();
                for (unsigned pass = 0; pass < passes; ++pass)
                    for (auto &word : words) evaluate_scalar(word);
                stop = Clock::now();
                scalar_times.push_back(duration_seconds(start, stop));
            } else {
                auto start = Clock::now();
                for (unsigned pass = 0; pass < passes; ++pass)
                    for (auto &word : words) evaluate_scalar(word);
                auto stop = Clock::now();
                scalar_times.push_back(duration_seconds(start, stop));

                reset_and_populate(words, seed);
                start = Clock::now();
                for (unsigned pass = 0; pass < passes; ++pass)
                    for (auto &word : words) evaluate_bit_sliced(word);
                stop = Clock::now();
                bit_times.push_back(duration_seconds(start, stop));
            }
        }

        reset_and_populate(words, seed);
        for (unsigned pass = 0; pass < passes; ++pass)
            for (auto &word : words) evaluate_scalar(word);
        verify(words, "pipeline scalar benchmark result");
        const auto scalar_hash = pipeline_checksum(words);

        reset_and_populate(words, seed);
        for (unsigned pass = 0; pass < passes; ++pass)
            for (auto &word : words) evaluate_bit_sliced(word);
        verify(words, "pipeline bit-sliced benchmark result");
        const auto bit_hash = pipeline_checksum(words);
        require(scalar_hash == bit_hash, "pipeline scalar/bit-sliced state checksums differ");

        const double bit_median = median(bit_times);
        const double scalar_median = median(scalar_times);
        const double evaluations = static_cast<double>(circuit_instances) * passes;
        const double bit_rate = evaluations / bit_median;
        const double scalar_rate = evaluations / scalar_median;
        const double speedup = scalar_median / bit_median;

        std::cout << "pipeline_working_set_mib=" << mib
                  << " actual_bytes=" << actual_bytes
                  << " circuit_instances=" << circuit_instances
                  << " passes=" << passes
                  << " bit_sliced_median_seconds=" << std::fixed << std::setprecision(6) << bit_median
                  << " scalar_median_seconds=" << scalar_median
                  << " bit_sliced_evaluations_per_second=" << std::setprecision(3) << bit_rate
                  << " scalar_evaluations_per_second=" << scalar_rate
                  << " speedup=" << speedup
                  << " checksum=" << bit_hash << " exact=true\n";

        if (!first_result) report << ",\n";
        first_result = false;
        report << "    {\"target_mib\":" << mib
               << ",\"actual_bytes\":" << actual_bytes
               << ",\"circuit_instances\":" << circuit_instances
               << ",\"passes_per_sample\":" << passes
               << ",\"repeats\":" << repeats
               << ",\"bit_sliced_median_seconds\":" << std::setprecision(9) << bit_median
               << ",\"scalar_median_seconds\":" << scalar_median
               << ",\"bit_sliced_evaluations_per_second\":" << std::setprecision(3) << bit_rate
               << ",\"scalar_evaluations_per_second\":" << scalar_rate
               << ",\"speedup\":" << speedup
               << ",\"checksum\":" << bit_hash
               << ",\"exact\":true}";
    }
    report << "\n  ],\n  \"interpretation\": \"Stateful software-emulated ALU/register-bank/ALU circuit population. Requested working set is not proof of L3 residency; no physical silicon replication is claimed.\"\n}\n";
    std::cout << "Pipeline benchmark report written to " << output_path << "\n";
}

} // namespace mf_pipeline

int main(int argc, char **argv) {
    try {
        bool quick = false, full = false, run_benchmark = false;
        std::string output = "matrixflow-pipeline-report.json";
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--self-test") {}
            else if (arg == "--quick") { quick = true; run_benchmark = true; }
            else if (arg == "--full") { full = true; run_benchmark = true; }
            else if (arg == "--output" && i + 1 < argc) output = argv[++i];
            else if (arg == "--help") {
                std::cout << "Usage: matrix_pipeline_benchmark [--self-test] [--quick|--full] [--output FILE]\\n";
                return 0;
            } else throw std::invalid_argument("unknown argument: " + arg);
        }
        mf_pipeline::self_test();
        if (run_benchmark) mf_pipeline::benchmark(quick && !full, output);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
