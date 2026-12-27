// MatrixFlow cache-resident distributed CPU benchmark.
// Each independent runner gets a 32 MiB read-only working set (two 16 MiB arrays).
// This does NOT reserve or expose hardware cache. It measures repeated reuse and
// reports the cache hierarchy advertised by Linux sysfs.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using clock_type = std::chrono::steady_clock;
static constexpr std::size_t TARGET_BYTES = 32ull * 1024 * 1024;
static constexpr int PASSES = 24;

static std::string read_text(const fs::path& p) {
    std::ifstream f(p);
    std::string s;
    if (f) std::getline(f, s);
    return s;
}
static void report_cache() {
    std::cout << "cache_hierarchy_begin\n";
    const fs::path root("/sys/devices/system/cpu/cpu0/cache");
    if (fs::exists(root)) {
        for (const auto& e : fs::directory_iterator(root)) {
            if (!e.is_directory()) continue;
            const auto level = read_text(e.path() / "level");
            const auto type = read_text(e.path() / "type");
            const auto size = read_text(e.path() / "size");
            const auto line = read_text(e.path() / "coherency_line_size");
            if (!level.empty())
                std::cout << "cache level=" << level << " type=" << type
                          << " size=" << size << " line_bytes=" << line << "\n";
        }
    } else {
        std::cout << "cache_detection=unavailable\n";
    }
    std::cout << "cache_hierarchy_end\n";
}
static double run_bytes(std::size_t total_bytes, int passes, double& checksum) {
    const std::size_t each = std::max<std::size_t>(1, total_bytes / (2 * sizeof(float)));
    std::vector<float> a(each), b(each);
    for (std::size_t i=0; i<each; ++i) {
        a[i] = float((i * 17u + 3u) % 101u) * 0.001f;
        b[i] = float((i * 29u + 7u) % 97u) * 0.002f;
    }
    volatile double sink = 0.0;
    const auto begin = clock_type::now();
    for (int p=0; p<passes; ++p) {
        double s0=0,s1=0,s2=0,s3=0,s4=0,s5=0,s6=0,s7=0;
        std::size_t i=0;
        for (; i+7<each; i+=8) {
            s0 += double(a[i])*b[i]; s1 += double(a[i+1])*b[i+1];
            s2 += double(a[i+2])*b[i+2]; s3 += double(a[i+3])*b[i+3];
            s4 += double(a[i+4])*b[i+4]; s5 += double(a[i+5])*b[i+5];
            s6 += double(a[i+6])*b[i+6]; s7 += double(a[i+7])*b[i+7];
        }
        for (; i<each; ++i) s0 += double(a[i])*b[i];
        sink += s0+s1+s2+s3+s4+s5+s6+s7;
    }
    const auto end = clock_type::now();
    checksum = double(sink);
    return std::chrono::duration<double>(end-begin).count();
}
int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: cache_fabric_bench <worker-id> <output-file>\n";
        return 2;
    }
    const int id = std::stoi(argv[1]);
    if (id < 0 || id > 3) return 3;
    report_cache();
    double checksum=0.0;
    const double seconds = run_bytes(TARGET_BYTES, PASSES, checksum);
    const double traffic = double(TARGET_BYTES) * PASSES;
    const double gbps = traffic / seconds / 1.0e9;
    std::ofstream out(argv[2]);
    if (!out) return 4;
    out << std::setprecision(17)
        << "worker " << id << "\n"
        << "working_set_bytes " << TARGET_BYTES << "\n"
        << "passes " << PASSES << "\n"
        << "elapsed_seconds " << seconds << "\n"
        << "effective_read_GBps " << gbps << "\n"
        << "checksum " << checksum << "\n";
    std::cout << "worker=" << id << " working_set_MiB=32 passes=" << PASSES
              << " elapsed_seconds=" << seconds << " effective_read_GBps=" << gbps
              << " checksum=" << checksum << " status=PASS\n";
    return std::isfinite(checksum) && seconds > 0.0 ? 0 : 5;
}
