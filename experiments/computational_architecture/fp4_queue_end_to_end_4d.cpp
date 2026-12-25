// Pass38: end-to-end accounting for full, scan-delta and queue-delta execution.
// Background construction and queue dependency setup are charged to their paths.
#define MATRIXFLOW_PASS24_LIBRARY_ONLY
#include "fp4_queue_delta_4d.cpp"
#undef MATRIXFLOW_PASS24_LIBRARY_ONLY

static double median38(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
static std::vector<State23> build_background38(const State23& initial, const State23& base,
                                                int side, int iterations) {
    std::vector<State23> background(static_cast<size_t>(iterations + 1));
    background[0] = initial;
    for (int t = 0; t < iterations; ++t) background[t + 1] = full_step23(background[t], base, side);
    return background;
}

int main(int argc, char** argv) {
    int side = 6, iterations = 3, changed_tiles = 8, queries = 1, repeats = 5;
    for (int i = 1; i < argc; ++i) {
        const std::string x = argv[i];
        if (x == "--tiles" && i + 1 < argc) side = std::atoi(argv[++i]);
        else if (x == "--iterations" && i + 1 < argc) iterations = std::atoi(argv[++i]);
        else if (x == "--changed-tiles" && i + 1 < argc) changed_tiles = std::atoi(argv[++i]);
        else if (x == "--queries" && i + 1 < argc) queries = std::atoi(argv[++i]);
        else if (x == "--repeats" && i + 1 < argc) repeats = std::atoi(argv[++i]);
        else return 2;
    }
    const int n = side * side * side * side;
    if (side < 2 || iterations < 1 || changed_tiles < 1 || changed_tiles > n ||
        queries < 1 || queries > 32 || repeats < 1) return 2;
    dims23[0] = 2 * side; dims23[1] = 2 * side; dims23[2] = 4 * side; dims23[3] = 4 * side;
    init_mul();

    State23 initial(n), base_input(n);
    uint32_t seed = 0x38a71ce5u;
    for (int t = 0; t < n; ++t) for (int k = 0; k < 64; ++k) {
        seed = seed * 1664525u + 1013904223u; initial[t][k] = (seed >> 24) & 15;
        seed = seed * 1664525u + 1013904223u; base_input[t][k] = (seed >> 24) & 15;
    }

    std::vector<State23> changed_inputs;
    std::vector<std::vector<uint8_t>> changed_masks;
    changed_inputs.reserve(static_cast<size_t>(queries));
    changed_masks.reserve(static_cast<size_t>(queries));
    for (int q = 0; q < queries; ++q) {
        changed_inputs.push_back(base_input);
        changed_masks.emplace_back(static_cast<size_t>(n), 0);
        for (int t = 0; t < changed_tiles; ++t) {
            const int tile = (t * 7919 + q * 104729) % n;
            changed_masks.back()[tile] = 1;
            for (int k = 0; k < 64; ++k)
                changed_inputs.back()[tile][k] ^= static_cast<uint8_t>((k + t + q * 3) % 15 + 1);
        }
    }
    std::vector<State23> references;
    references.reserve(static_cast<size_t>(queries));
    for (int q = 0; q < queries; ++q)
        references.push_back(full_perturbed23(initial, changed_inputs[q], side, iterations));

    std::vector<double> full_ms, scan_total_ms, queue_total_ms;
    std::vector<double> scan_background_ms, scan_incremental_ms;
    std::vector<double> queue_background_ms, queue_setup_ms, queue_incremental_ms;
    uint64_t checksum = 0;
    for (int r = 0; r < repeats; ++r) {
        auto full_start = Clock::now();
        bool full_ok = true;
        for (int q = 0; q < queries; ++q) {
            const State23 output = full_perturbed23(initial, changed_inputs[q], side, iterations);
            full_ok = full_ok && equal23(output, references[q]);
            checksum += hash23(output);
        }
        auto full_end = Clock::now();
        if (!full_ok) return 3;

        auto scan_start = Clock::now();
        auto bg_scan = build_background38(initial, base_input, side, iterations);
        auto scan_bg_end = Clock::now();
        bool scan_ok = true;
        for (int q = 0; q < queries; ++q) {
            const State23 output = scan_delta24(initial, changed_inputs[q], bg_scan,
                                                changed_masks[q], side, iterations);
            scan_ok = scan_ok && equal23(output, references[q]);
        }
        auto scan_end = Clock::now();
        if (!scan_ok) return 4;

        auto queue_start = Clock::now();
        auto bg_queue = build_background38(initial, base_input, side, iterations);
        auto queue_bg_end = Clock::now();
        const auto dependents = build_dependents24(side);
        auto queue_setup_end = Clock::now();
        bool queue_ok = true;
        for (int q = 0; q < queries; ++q) {
            const State23 output = queue_delta24(initial, changed_inputs[q], bg_queue,
                                                 changed_masks[q], dependents, side, iterations);
            queue_ok = queue_ok && equal23(output, references[q]);
        }
        auto queue_end = Clock::now();
        if (!queue_ok) return 5;

        full_ms.push_back(std::chrono::duration<double, std::milli>(full_end - full_start).count());
        scan_total_ms.push_back(std::chrono::duration<double, std::milli>(scan_end - scan_start).count());
        queue_total_ms.push_back(std::chrono::duration<double, std::milli>(queue_end - queue_start).count());
        scan_background_ms.push_back(std::chrono::duration<double, std::milli>(scan_bg_end - scan_start).count());
        scan_incremental_ms.push_back(std::chrono::duration<double, std::milli>(scan_end - scan_bg_end).count());
        queue_background_ms.push_back(std::chrono::duration<double, std::milli>(queue_bg_end - queue_start).count());
        queue_setup_ms.push_back(std::chrono::duration<double, std::milli>(queue_setup_end - queue_bg_end).count());
        queue_incremental_ms.push_back(std::chrono::duration<double, std::milli>(queue_end - queue_setup_end).count());
    }
    const double fm = median38(full_ms), sm = median38(scan_total_ms), qm = median38(queue_total_ms);
    const char* revision = std::getenv("GITHUB_SHA");
    std::cout << std::fixed << std::setprecision(6)
      << "{\"experiment\":\"pass38_queue_end_to_end_accounting\",\"source_revision\":\""
      << (revision ? revision : "local") << "\",\"compiler\":\"" << __VERSION__ << "\""
      << ",\"tiles_per_axis\":" << side
      << ",\"tiles\":" << n << ",\"iterations\":" << iterations
      << ",\"changed_input_tiles_per_query\":" << changed_tiles << ",\"queries_reusing_background\":" << queries
      << ",\"repeats\":" << repeats
      << ",\"full_recompute_ms\":" << fm << ",\"scan_end_to_end_ms\":" << sm
      << ",\"queue_end_to_end_ms\":" << qm
      << ",\"scan_background_build_ms\":" << median38(scan_background_ms)
      << ",\"scan_incremental_batch_ms\":" << median38(scan_incremental_ms)
      << ",\"queue_background_build_ms\":" << median38(queue_background_ms)
      << ",\"queue_dependency_setup_ms\":" << median38(queue_setup_ms)
      << ",\"queue_incremental_batch_ms\":" << median38(queue_incremental_ms)
      << ",\"full_over_scan_end_to_end\":" << fm / sm
      << ",\"full_over_queue_end_to_end\":" << fm / qm
      << ",\"background_included\":true,\"queue_setup_included\":true"
      << ",\"query_mutation_preparation_included\":false,\"exact_match\":true,\"checksum\":" << checksum << "}\n";
}
