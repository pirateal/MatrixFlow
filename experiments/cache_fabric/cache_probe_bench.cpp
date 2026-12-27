// MatrixFlow cache and memory-characterisation benchmark.
// Separates streaming bandwidth from dependent-load latency. No cache capacity
// is reserved: sizes are working-set probes only.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
static volatile double g_sink = 0.0;
static volatile std::uint32_t g_index_sink = 0;

static std::string read_line(const fs::path& p) {
    std::ifstream f(p);
    std::string s;
    if (f) std::getline(f, s);
    return s;
}
static void report_machine() {
    std::string cpu;
    {
        std::ifstream f("/proc/cpuinfo");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("model name", 0) == 0) {
                cpu = line.substr(line.find(':') + 2);
                break;
            }
        }
    }
    std::cout << "META,cpu_model,\"" << cpu << "\"\n";
    std::set<std::tuple<std::string,std::string,std::string,std::string,std::string>> seen;
    for (const auto& cpu_dir : fs::directory_iterator("/sys/devices/system/cpu")) {
        const auto name = cpu_dir.path().filename().string();
        if (name.rfind("cpu", 0) != 0 || name.size() <= 3 ||
            !std::isdigit(static_cast<unsigned char>(name[3]))) continue;
        const fs::path root = cpu_dir.path() / "cache";
        if (!fs::exists(root)) continue;
        for (const auto& idx : fs::directory_iterator(root)) {
            if (!idx.is_directory()) continue;
            const auto level = read_line(idx.path()/"level");
            const auto type = read_line(idx.path()/"type");
            const auto size = read_line(idx.path()/"size");
            const auto id = read_line(idx.path()/"id");
            const auto shared = read_line(idx.path()/"shared_cpu_list");
            if (level.empty() || size.empty()) continue;
            auto key = std::make_tuple(level,type,id,shared,size);
            if (seen.insert(key).second)
                std::cout << "CACHE," << level << ',' << type << ',' << size << ',' << id << ',' << shared << '\n';
        }
    }
    std::string flags;
    {
        std::ifstream f("/proc/cpuinfo");
        std::string line;
        while (std::getline(f,line))
            if (line.rfind("flags",0)==0) { flags=line.substr(line.find(':')+1); break; }
    }
    auto has = [&](const std::string& feature) {
        std::istringstream ss(flags); std::string token;
        while (ss >> token) if (token == feature) return true;
        return false;
    };
    std::cout << "ISA,avx2," << (has("avx2") ? "yes" : "no") << '\n';
    std::cout << "ISA,avx512f," << (has("avx512f") ? "yes" : "no") << '\n';
    std::cout << "ISA,avx512_vnni," << (has("avx512_vnni") ? "yes" : "no") << '\n';
    std::cout << "ISA,avx_vnni," << (has("avx_vnni") ? "yes" : "no") << '\n';
}

template<class Fn> static double median_seconds(Fn fn, int reps) {
    std::vector<double> samples;
    fn(); // warm-up
    for (int r=0; r<reps; ++r) {
        const auto a = Clock::now(); fn(); const auto b = Clock::now();
        samples.push_back(std::chrono::duration<double>(b-a).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size()/2];
}
static void benchmark_streams(double target_seconds) {
    const std::vector<std::uint64_t> working_bytes = {
        32ull<<10, 64ull<<10, 256ull<<10, 1ull<<20,
        4ull<<20, 16ull<<20, 64ull<<20, 256ull<<20
    };
    std::cout << "STREAM,working_set_bytes,kernel,median_seconds,GB_per_s,passes,checksum\n";
    for (auto bytes : working_bytes) {
        const std::size_t n = static_cast<std::size_t>(bytes / sizeof(float));
        std::vector<float> a(n), b(n), c(n);
        for (std::size_t i=0;i<n;++i) {
            a[i] = float((i*17u+3u)%251u)*0.001f;
            b[i] = float((i*29u+7u)%239u)*0.002f;
        }
        auto run = [&](const char* label, std::uint64_t bytes_per_pass, auto kernel) {
            std::uint64_t passes=0;
            double checksum=0.0;
            const auto begin=Clock::now();
            do {
                checksum += kernel();
                ++passes;
            } while (std::chrono::duration<double>(Clock::now()-begin).count() < target_seconds);
            const double seconds=std::chrono::duration<double>(Clock::now()-begin).count();
            const double gbps=(double(bytes_per_pass)*double(passes))/seconds/1.0e9;
            g_sink += checksum;
            std::cout << "STREAM," << bytes << ',' << label << ',' << std::setprecision(9)
                      << seconds << ',' << gbps << ',' << passes << ',' << checksum << '\n';
        };
        run("read_sum", bytes, [&]() {
            double sum=0;
            for (std::size_t i=0;i<n;++i) sum += a[i];
            return sum;
        });
        run("copy", 2*bytes, [&]() {
            std::memcpy(c.data(),a.data(),static_cast<std::size_t>(bytes));
            return double(c[n/2]);
        });
        run("triad", 3*bytes, [&]() {
            for (std::size_t i=0;i<n;++i) c[i]=a[i]+0.5f*b[i];
            return double(c[n/2]);
        });
        if (std::abs(c[n/2]-(a[n/2]+0.5f*b[n/2])) > 1e-6f) {
            std::cerr << "STREAM_VALIDATION=FAIL bytes=" << bytes << '\n';
            std::exit(4);
        }
    }
}
static void benchmark_pointer_chase() {
    const std::vector<std::size_t> nodes = {4096,16384,65536,262144,1048576,8388608};
    constexpr std::uint64_t steps=2000000ull;
    std::cout << "LATENCY,nodes,working_set_bytes,median_ns_per_dependent_load,steps,final_index\n";
    for (std::size_t n : nodes) {
        std::vector<std::uint32_t> order(n), next(n);
        std::iota(order.begin(),order.end(),0u);
        std::mt19937 rng(0x4d465052u ^ static_cast<std::uint32_t>(n));
        std::shuffle(order.begin(),order.end(),rng);
        for (std::size_t i=0;i<n;++i) next[order[i]]=order[(i+1)%n];
        auto chase = [&]() {
            std::uint32_t cur=order[0];
            for (std::uint64_t i=0;i<steps;++i) cur=next[cur];
            g_index_sink=cur;
        };
        const double sec=median_seconds(chase,3);
        std::cout << "LATENCY," << n << ',' << (n*sizeof(std::uint32_t)) << ','
                  << std::setprecision(9) << (sec*1.0e9/double(steps)) << ','
                  << steps << ',' << g_index_sink << '\n';
    }
}
int main(int argc,char**argv) {
    double target=0.08;
    if (argc>1) target=std::stod(argv[1]);
    if (!(target>=0.02 && target<=1.0)) {
        std::cerr << "sample seconds must be 0.02..1.0\n";
        return 2;
    }
    report_machine();
    benchmark_streams(target);
    benchmark_pointer_chase();
    std::cout << "CACHE_PROBE=PASS sink=" << std::setprecision(17) << g_sink << '\n';
    return 0;
}
