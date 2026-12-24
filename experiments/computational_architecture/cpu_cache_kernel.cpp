// MatrixFlow Pass 5: separate cache tiling from AVX2 vectorisation.
// Build: c++ -O3 -std=c++17 -Wall -Wextra -pedantic cpu_cache_kernel.cpp -o cpu_cache_kernel
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

using Clock = std::chrono::steady_clock;
using Vec = std::vector<float>;
using Kernel = void (*)(const Vec&, const Vec&, Vec&, int, int);

static std::size_t detect_l2_bytes() {
#if defined(__linux__)
    for (int i = 0; i < 16; ++i) {
        const std::string base = "/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(i) + "/";
        std::ifstream level_file(base + "level"), type_file(base + "type"), size_file(base + "size");
        int level = 0; std::string type, size;
        if (!(level_file >> level) || !(type_file >> type) || !(size_file >> size)) continue;
        if (level != 2 || (type != "Unified" && type != "Data")) continue;
        std::size_t multiplier = 1;
        if (!size.empty() && (size.back() == 'K' || size.back() == 'k')) multiplier = 1024;
        else if (!size.empty() && (size.back() == 'M' || size.back() == 'm')) multiplier = 1024 * 1024;
        if (multiplier != 1) size.pop_back();
        try { return static_cast<std::size_t>(std::stoull(size)) * multiplier; }
        catch (...) { continue; }
    }
#endif
    return 256 * 1024; // estimate only; source is reported in JSON
}

static bool has_avx2() {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

static void reference(const Vec& a, const Vec& b, Vec& c, int n, int) {
    std::fill(c.begin(), c.end(), 0.0f);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            const float aik = a[static_cast<std::size_t>(i) * n + k];
            const std::size_t br = static_cast<std::size_t>(k) * n;
            const std::size_t cr = static_cast<std::size_t>(i) * n;
            for (int j = 0; j < n; ++j) c[cr + j] += aik * b[br + j];
        }
}

static void blocked_scalar(const Vec& a, const Vec& b, Vec& c, int n, int tile) {
    std::fill(c.begin(), c.end(), 0.0f);
    for (int ii = 0; ii < n; ii += tile)
      for (int kk = 0; kk < n; kk += tile)
        for (int jj = 0; jj < n; jj += tile) {
          const int imax=std::min(ii+tile,n), kmax=std::min(kk+tile,n), jmax=std::min(jj+tile,n);
          for (int i=ii; i<imax; ++i) {
            const std::size_t ar=static_cast<std::size_t>(i)*n;
            for (int k=kk; k<kmax; ++k) {
              const float av=a[ar+k]; const std::size_t br=static_cast<std::size_t>(k)*n;
              for (int j=jj; j<jmax; ++j) c[ar+j] += av*b[br+j];
            }
          }
        }
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
__attribute__((target("avx2")))
static void blocked_avx2_impl(const Vec& a, const Vec& b, Vec& c, int n, int tile) {
    std::fill(c.begin(), c.end(), 0.0f);
    for (int ii=0; ii<n; ii+=tile)
      for (int kk=0; kk<n; kk+=tile)
        for (int jj=0; jj<n; jj+=tile) {
          const int imax=std::min(ii+tile,n), kmax=std::min(kk+tile,n), jmax=std::min(jj+tile,n);
          for (int i=ii; i<imax; ++i) {
            const std::size_t ar=static_cast<std::size_t>(i)*n;
            for (int k=kk; k<kmax; ++k) {
              const __m256 av=_mm256_set1_ps(a[ar+k]); const std::size_t br=static_cast<std::size_t>(k)*n;
              int j=jj;
              for (; j+8<=jmax; j+=8) {
                const __m256 bv=_mm256_loadu_ps(&b[br+j]);
                const __m256 cv=_mm256_loadu_ps(&c[ar+j]);
                _mm256_storeu_ps(&c[ar+j],_mm256_add_ps(cv,_mm256_mul_ps(av,bv)));
              }
              for (; j<jmax; ++j) c[ar+j] += a[ar+k]*b[br+j];
            }
          }
        }
}
#endif

static void blocked_avx2(const Vec& a, const Vec& b, Vec& c, int n, int tile) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    blocked_avx2_impl(a,b,c,n,tile);
#else
    blocked_scalar(a,b,c,n,tile);
#endif
}

static double median(std::vector<double> v) {
    std::sort(v.begin(),v.end()); return v[v.size()/2];
}
static double measure(Kernel fn, const Vec& a, const Vec& b, Vec& c, int n, int tile, int reps) {
    fn(a,b,c,n,tile); // warm-up outside the timed samples
    std::vector<double> samples;
    for (int r=0;r<reps;++r) {
        const auto t0=Clock::now(); fn(a,b,c,n,tile); const auto t1=Clock::now();
        samples.push_back(std::chrono::duration<double,std::milli>(t1-t0).count());
    }
    return median(samples);
}
static float max_error(const Vec& a, const Vec& b) {
    float e=0.0f;
    for (std::size_t i=0;i<a.size();++i) e=std::max(e,std::fabs(a[i]-b[i]));
    return e;
}

int main(int argc, char** argv) {
    int n=256, reps=7; bool smoke=false;
    for (int i=1;i<argc;++i) {
        const std::string arg=argv[i];
        if (arg=="--smoke") smoke=true;
        else if (arg=="--n" && i+1<argc) n=std::atoi(argv[++i]);
        else if (arg=="--repeats" && i+1<argc) reps=std::atoi(argv[++i]);
    }
    if (smoke) { n=96; reps=3; }
    if (n<=0 || reps<=0) { std::cerr<<"invalid n/repeats\n"; return 2; }
    const std::size_t count=static_cast<std::size_t>(n)*n;
    Vec a(count),b(count),ref(count),out(count),check(count);
    uint32_t seed=1234567;
    auto randf=[&seed](){ seed=seed*1664525u+1013904223u; return (static_cast<float>((seed>>8)&0xffff)/32768.0f)-1.0f; };
    for (std::size_t i=0;i<count;++i) { a[i]=randf(); b[i]=randf(); }
    const std::size_t l2=detect_l2_bytes();
    int auto_tile=static_cast<int>(std::sqrt(static_cast<double>(l2*3/4)/(3.0*sizeof(float))));
    auto_tile=std::max(8,std::min(128,(auto_tile/8)*8)); auto_tile=std::min(auto_tile,n);
    const bool avx2=has_avx2();
    reference(a,b,ref,n,0);
    std::vector<int> tiles{16,32,64,auto_tile};
    std::sort(tiles.begin(),tiles.end()); tiles.erase(std::unique(tiles.begin(),tiles.end()),tiles.end());
    std::cout<<std::fixed<<std::setprecision(6);
    std::cout<<"{\"n\":"<<n<<",\"l2_bytes\":"<<l2<<",\"l2_source\":\""
#if defined(__linux__)
             <<"linux_sysfs"
#else
             <<"fallback_estimate"
#endif
             <<"\" ,\"avx2\":"<<(avx2?"true":"false")<<",\"warmup\":true,\"results\":[";
    bool first=true;
    for (int tile:tiles) {
        if (tile>n) continue;
        blocked_scalar(a,b,out,n,tile); const float scalar_err=max_error(ref,out);
        const double scalar_ms=measure(blocked_scalar,a,b,out,n,tile,reps);
        double avx_ms=scalar_ms; float avx_err=scalar_err;
        if (avx2) {
            blocked_avx2(a,b,out,n,tile); avx_err=max_error(ref,out);
            avx_ms=measure(blocked_avx2,a,b,out,n,tile,reps);
        }
        const double ref_ms=measure(reference,a,b,check,n,0,reps);
        if (!first) std::cout<<",";
        first=false;
        std::cout<<"{\"tile\":"<<tile<<",\"scalar_blocked_error\":"<<scalar_err
                 <<",\"avx2_blocked_error\":"<<avx_err<<",\"reference_ms\":"<<ref_ms
                 <<",\"scalar_blocked_ms\":"<<scalar_ms<<",\"avx2_blocked_ms\":"<<avx_ms
                 <<",\"tiling_speedup\":"<<(ref_ms/scalar_ms)
                 <<",\"tiling_plus_simd_speedup\":"<<(ref_ms/avx_ms)<<"}";
    }
    std::cout<<"]}\n";
    return 0;
}
