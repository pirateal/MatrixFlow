// Fused AVX2 signed-INT4 unpack + dot product.
// Expands low/high nibbles directly in registers; no decoded scratch arrays.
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

static inline int8_t dec(uint8_t x) { x &= 15; return int8_t(x < 8 ? x : int(x)-16); }
static inline int8_t get(const std::vector<uint8_t>& p,size_t i) {
    const uint8_t v=p[i>>1]; return dec((i&1)?(v>>4):v);
}
static std::vector<uint8_t> packed(size_t n,uint32_t seed) {
    std::mt19937 r(seed); std::vector<uint8_t> v(n/2);
    for(auto& x:v) { x=uint8_t(r()); }\n    return v;
}
static int64_t scalar(const std::vector<uint8_t>&a,const std::vector<uint8_t>&b,size_t n) {
    int64_t s=0; for(size_t i=0;i<n;++i)s+=int32_t(get(a,i))*int32_t(get(b,i)); return s;
}
#ifdef MF_AVX2
static inline __m256i signed_nibbles(__m256i x) {
    const __m256i mask=_mm256_set1_epi16(15);
    const __m256i sign=_mm256_set1_epi16(8);
    x=_mm256_and_si256(x,mask);
    return _mm256_sub_epi16(_mm256_xor_si256(x,sign),sign);
}
static int64_t fused_avx2(const std::vector<uint8_t>&a,const std::vector<uint8_t>&b,size_t n) {
    const __m256i ones=_mm256_set1_epi16(1);
    const __m256i mask=_mm256_set1_epi16(15);
    __m256i acc_lo=_mm256_setzero_si256(), acc_hi=_mm256_setzero_si256();
    for(size_t i=0;i<n;i+=32) {
        const auto pa=_mm_loadu_si128(reinterpret_cast<const __m128i*>(a.data()+i/2));
        const auto pb=_mm_loadu_si128(reinterpret_cast<const __m128i*>(b.data()+i/2));
        const __m256i aw=_mm256_cvtepu8_epi16(pa), bw=_mm256_cvtepu8_epi16(pb);
        const __m256i alo=signed_nibbles(_mm256_and_si256(aw,mask));
        const __m256i blo=signed_nibbles(_mm256_and_si256(bw,mask));
        const __m256i ahi=signed_nibbles(_mm256_and_si256(_mm256_srli_epi16(aw,4),mask));
        const __m256i bhi=signed_nibbles(_mm256_and_si256(_mm256_srli_epi16(bw,4),mask));
        acc_lo=_mm256_add_epi32(acc_lo,_mm256_madd_epi16(alo,blo));
        acc_hi=_mm256_add_epi32(acc_hi,_mm256_madd_epi16(ahi,bhi));
    }
    alignas(32) int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes),_mm256_add_epi32(acc_lo,acc_hi));
    int64_t sum=0; for(int32_t x:lanes)sum+=x; return sum;
}
#endif
static volatile int64_t sink=0;
template<class F> static double median_ms(F f,int reps) {
    std::vector<double> t;
    for(int i=0;i<reps;++i){auto a=std::chrono::steady_clock::now();sink=f();auto b=std::chrono::steady_clock::now();t.push_back(std::chrono::duration<double,std::milli>(b-a).count());}
    std::sort(t.begin(),t.end()); return t[t.size()/2];
}
int main(int argc,char**argv) {
    const size_t n=argc>1?std::strtoull(argv[1],nullptr,10):1048576;
    const int reps=argc>2?std::max(3,std::atoi(argv[2])):5;
    if(n<32||n%32){std::cerr<<"N must be >=32 and divisible by 32\n";return 2;}
    auto a=packed(n,0x1234),b=packed(n,0x5678);
    const int64_t ref=scalar(a,b,n);
    const double st=median_ms([&]{return scalar(a,b,n);},reps);
    std::cout<<"engine=packed_scalar n="<<n<<" median_ms="<<st<<" checksum="<<ref<<"\n";
#ifdef MF_AVX2
    if(!__builtin_cpu_supports("avx2"))return 77;
    const int64_t got=fused_avx2(a,b,n);
    if(got!=ref){std::cerr<<"fused AVX2 mismatch ref="<<ref<<" got="<<got<<"\n";return 3;}
    const double vt=median_ms([&]{return fused_avx2(a,b,n);},reps);
    std::cout<<"engine=fused_avx2_nibble_dot n="<<n<<" median_ms="<<vt
             <<" speedup="<<st/vt<<" checksum="<<got<<" correctness=PASS\n";
#else
    std::cout<<"engine=fused_avx2_nibble_dot status=not_built\n";
#endif
    return 0;
}
