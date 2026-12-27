// MatrixFlow packed signed-INT4 dot product using AVX2 VPMADDUBSW/VPMADDWD.
// AVX2 path maps signed A in [-8,7] to unsigned A+8, multiplies by signed B,
// then subtracts 8*sum(B). Pairwise products stay within int16_t ([-240,210]),
// so VPMADDUBSW does not saturate for this exact operand range.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>
#ifdef MF_AVX2
#include <immintrin.h>
#endif

static inline int8_t decode4(uint8_t x) {
    x &= 15;
    return static_cast<int8_t>(x < 8 ? x : int(x) - 16);
}
static inline int8_t get4(const std::vector<uint8_t>& p, size_t i) {
    uint8_t b=p[i>>1];
    return decode4((i&1)?(b>>4):b);
}
static std::vector<uint8_t> make_packed(size_t n,uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> p(n/2);
    for(auto& x:p)x=uint8_t(rng());
    return p;
}
static int64_t scalar_dot(const std::vector<uint8_t>& a,
                          const std::vector<uint8_t>& b,size_t n) {
    int64_t sum=0;
    for(size_t i=0;i<n;++i)sum+=int32_t(get4(a,i))*int32_t(get4(b,i));
    return sum;
}
#ifdef MF_AVX2
static int64_t avx2_dot(const std::vector<uint8_t>& a,
                        const std::vector<uint8_t>& b,size_t n) {
    alignas(32) uint8_t au[32];
    alignas(32) int8_t bs[32];
    const __m256i ones=_mm256_set1_epi16(1);
    __m256i accum=_mm256_setzero_si256();
    int64_t sum_b=0;
    for(size_t base=0;base<n;base+=32) {
        for(size_t k=0;k<32;++k) {
            const int8_t av=get4(a,base+k);
            const int8_t bv=get4(b,base+k);
            au[k]=uint8_t(int(av)+8);
            bs[k]=bv;
            sum_b+=bv;
        }
        const __m256i va=_mm256_load_si256(reinterpret_cast<const __m256i*>(au));
        const __m256i vb=_mm256_load_si256(reinterpret_cast<const __m256i*>(bs));
        const __m256i pair16=_mm256_maddubs_epi16(va,vb);
        const __m256i group32=_mm256_madd_epi16(pair16,ones);
        accum=_mm256_add_epi32(accum,group32);
    }
    alignas(32) int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes),accum);
    int64_t total=0;
    for(int32_t x:lanes)total+=x;
    return total-8*sum_b;
}
#endif
static volatile int64_t sink=0;
template<class F> static double median_ms(F fn,int reps) {
    std::vector<double> times;
    for(int r=0;r<reps;++r) {
        auto t0=std::chrono::steady_clock::now();
        sink=fn();
        auto t1=std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double,std::milli>(t1-t0).count());
    }
    std::sort(times.begin(),times.end());
    return times[times.size()/2];
}
int main(int argc,char**argv) {
    const size_t n=argc>1?std::strtoull(argv[1],nullptr,10):1048576;
    const int reps=argc>2?std::max(3,std::atoi(argv[2])):5;
    if(n<32||n%32){std::cerr<<"N must be >=32 and divisible by 32\n";return 2;}
    auto a=make_packed(n,0x1234),b=make_packed(n,0x5678);
    const int64_t ref=scalar_dot(a,b,n);
    const double scalar=median_ms([&]{return scalar_dot(a,b,n);},reps);
    std::cout<<"engine=packed_scalar n="<<n<<" median_ms="<<scalar
             <<" checksum="<<ref<<"\n";
#ifdef MF_AVX2
    if(!__builtin_cpu_supports("avx2"))return 77;
    const int64_t got=avx2_dot(a,b,n);
    if(got!=ref){std::cerr<<"AVX2 mismatch scalar="<<ref<<" avx2="<<got<<"\n";return 3;}
    const double simd=median_ms([&]{return avx2_dot(a,b,n);},reps);
    std::cout<<"engine=packed_avx2_maddubs n="<<n<<" median_ms="<<simd
             <<" speedup="<<scalar/simd<<" checksum="<<got
             <<" correctness=PASS\n";
#else
    std::cout<<"engine=packed_avx2_maddubs status=not_built\n";
#endif
    return 0;
}
