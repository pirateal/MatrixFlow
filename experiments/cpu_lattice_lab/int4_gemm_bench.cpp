// MatrixFlow packed signed-INT4 matrix multiply benchmark.
// Inputs are generated and staged before timing. Scalar packed decoding is the
// exact oracle; unpacked INT8 and fused packed AVX2 paths are compared separately.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

using Clock=std::chrono::steady_clock;
static volatile std::uint64_t g_sink=0;
static inline int8_t signed4(unsigned x) { x&=15u; return int8_t(x<8u?int(x):int(x)-16); }
static inline int8_t get4(const std::vector<std::uint8_t>& p,std::size_t i) {
    const auto v=p[i>>1];
    return signed4((i&1u)?(v>>4):v);
}
struct Inputs {
    int m{},k{},n{};
    std::vector<std::uint8_t> a;  // M x K, row major packed INT4
    std::vector<std::uint8_t> bt; // N x K, transposed B, row-major packed INT4
    std::vector<std::int8_t> au, btu;
};
static void pack_row(const std::int8_t* src,int count,std::vector<std::uint8_t>& dst,std::size_t base_byte) {
    for(int i=0;i<count;i+=2) {
        const std::uint8_t lo=static_cast<std::uint8_t>(src[i])&15u;
        const std::uint8_t hi=(i+1<count)?(static_cast<std::uint8_t>(src[i+1])&15u):0u;
        dst[base_byte+std::size_t(i/2)]=std::uint8_t(lo|(hi<<4));
    }
}
static Inputs make_inputs(int dim) {
    Inputs x{};
    x.m=dim; x.k=dim; x.n=dim;
    std::mt19937 rng(0x4d465034u+static_cast<std::uint32_t>(dim));
    std::uniform_int_distribution<int> d(-8,7);
    std::vector<std::int8_t> a_values(std::size_t(dim)*dim), b_values(std::size_t(dim)*dim);
    for(auto& v:a_values)v=static_cast<std::int8_t>(d(rng));
    for(auto& v:b_values)v=static_cast<std::int8_t>(d(rng));
    x.au=a_values;
    x.btu.resize(std::size_t(dim)*dim);
    for(int j=0;j<dim;++j)for(int q=0;q<dim;++q)
        x.btu[std::size_t(j)*dim+q]=b_values[std::size_t(q)*dim+j];
    x.a.resize((a_values.size()+1)/2);
    x.bt.resize((x.btu.size()+1)/2);
    for(int i=0;i<dim;++i) {
        pack_row(a_values.data()+std::size_t(i)*dim,dim,x.a,std::size_t(i)*((dim+1)/2));
        pack_row(x.btu.data()+std::size_t(i)*dim,dim,x.bt,std::size_t(i)*((dim+1)/2));
    }
    return x;
}
using Output=std::vector<std::int64_t>;
static Output gemm_scalar_packed(const Inputs& x) {
    Output c(std::size_t(x.m)*x.n);
    for(int i=0;i<x.m;++i)for(int j=0;j<x.n;++j) {
        const std::size_t ao=std::size_t(i)*x.k, bo=std::size_t(j)*x.k;
        std::int64_t sum=0;
        for(int q=0;q<x.k;++q)
            sum+=std::int32_t(get4(x.a,ao+q))*std::int32_t(get4(x.bt,bo+q));
        c[std::size_t(i)*x.n+j]=sum;
    }
    return c;
}
static Output gemm_unpacked_i8(const Inputs& x) {
    Output c(std::size_t(x.m)*x.n);
    for(int i=0;i<x.m;++i)for(int j=0;j<x.n;++j) {
        const std::size_t ao=std::size_t(i)*x.k, bo=std::size_t(j)*x.k;
        std::int64_t sum=0;
        for(int q=0;q<x.k;++q)
            sum+=std::int32_t(x.au[ao+q])*std::int32_t(x.btu[bo+q]);
        c[std::size_t(i)*x.n+j]=sum;
    }
    return c;
}
#if defined(__AVX2__)
static inline __m256i sign_nibbles(__m256i v) {
    const __m256i mask=_mm256_set1_epi16(15), sign=_mm256_set1_epi16(8);
    v=_mm256_and_si256(v,mask);
    return _mm256_sub_epi16(_mm256_xor_si256(v,sign),sign);
}
static inline std::int64_t dot_packed_avx2(const std::uint8_t* a,const std::uint8_t* b,int k) {
    __m256i alo_acc=_mm256_setzero_si256(), ahi_acc=_mm256_setzero_si256();
    int q=0;
    for(;q+32<=k;q+=32) {
        const __m128i ap=_mm_loadu_si128(reinterpret_cast<const __m128i*>(a+q/2));
        const __m128i bp=_mm_loadu_si128(reinterpret_cast<const __m128i*>(b+q/2));
        const __m256i aw=_mm256_cvtepu8_epi16(ap), bw=_mm256_cvtepu8_epi16(bp);
        const __m256i al=sign_nibbles(aw), bl=sign_nibbles(bw);
        const __m256i ah=sign_nibbles(_mm256_srli_epi16(aw,4));
        const __m256i bh=sign_nibbles(_mm256_srli_epi16(bw,4));
        alo_acc=_mm256_add_epi32(alo_acc,_mm256_madd_epi16(al,bl));
        ahi_acc=_mm256_add_epi32(ahi_acc,_mm256_madd_epi16(ah,bh));
    }
    alignas(32) std::int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes),_mm256_add_epi32(alo_acc,ahi_acc));
    std::int64_t sum=0;
    for(auto v:lanes)sum+=v;
    for(;q<k;++q)
        sum+=std::int32_t(signed4((a[q/2]>>((q&1)*4))&15u))*
             std::int32_t(signed4((b[q/2]>>((q&1)*4))&15u));
    return sum;
}
static Output gemm_fused_avx2(const Inputs& x) {
    Output c(std::size_t(x.m)*x.n);
    for(int i=0;i<x.m;++i)for(int j=0;j<x.n;++j) {
        const auto* a=x.a.data()+std::size_t(i)*((x.k+1)/2);
        const auto* b=x.bt.data()+std::size_t(j)*((x.k+1)/2);
        c[std::size_t(i)*x.n+j]=dot_packed_avx2(a,b,x.k);
    }
    return c;
}
#endif
static std::uint64_t checksum(const Output& v) {
    std::uint64_t h=1469598103934665603ull;
    for(std::size_t i=0;i<v.size();++i) {
        h^=static_cast<std::uint64_t>(v[i])+i*0x9e3779b97f4a7c15ull;
        h*=1099511628211ull;
    }
    return h;
}
template<class Fn> static double median_ms(Fn fn,int reps) {
    std::vector<double> t;
    fn();
    for(int r=0;r<reps;++r) {
        const auto a=Clock::now();
        auto v=fn();
        const auto b=Clock::now();
        g_sink^=checksum(v);
        t.push_back(std::chrono::duration<double,std::milli>(b-a).count());
    }
    std::sort(t.begin(),t.end());
    return t[t.size()/2];
}
int main(int argc,char**argv) {
    const int reps=argc>1?std::max(3,std::atoi(argv[1])):3;
    std::cout<<"META,format,signed_int4_packed_nibble;accumulator,int64;timing,kernel_only_inputs_prepared;reps,"<<reps<<"\n";
    for(int dim:{64,128,256,512}) {
        const auto prep_start=Clock::now();
        const Inputs prepared=make_inputs(dim);
        const auto prep_end=Clock::now();
        const double prep_ms=std::chrono::duration<double,std::milli>(prep_end-prep_start).count();
        std::cout<<"PREPROCESS,dim="<<dim<<",ms="<<std::setprecision(8)<<prep_ms
                 <<",packed_input_bytes="<<(prepared.a.size()+prepared.bt.size())
                 <<",unpacked_staging_bytes="<<(prepared.au.size()+prepared.btu.size())<<"\n";
        const auto ref=gemm_scalar_packed(prepared);
        const auto refhash=checksum(ref);
        const double scalar_ms=median_ms([&]{return gemm_scalar_packed(prepared);},reps);
        std::cout<<"GEMM,dim="<<dim<<",K="<<dim<<",kernel=scalar_packed,median_ms="<<std::setprecision(8)<<scalar_ms
                 <<",MAC_s="<<(double(dim)*dim*dim/(scalar_ms/1000.0))
                 <<",GOPS="<<(2.0*double(dim)*dim*dim/(scalar_ms/1000.0)/1.0e9)
                 <<",checksum="<<refhash<<"\n";
        const double unpacked_ms=median_ms([&]{return gemm_unpacked_i8(prepared);},reps);
        const auto unpacked=gemm_unpacked_i8(prepared);
        if(unpacked!=ref) { std::cerr<<"INT4_UNPACKED_REFERENCE=FAIL dim="<<dim<<"\n"; return 4; }
        std::cout<<"GEMM,dim="<<dim<<",K="<<dim<<",kernel=unpacked_i8,median_ms="<<unpacked_ms
                 <<",MAC_s="<<(double(dim)*dim*dim/(unpacked_ms/1000.0))
                 <<",GOPS="<<(2.0*double(dim)*dim*dim/(unpacked_ms/1000.0)/1.0e9)
                 <<",speedup_vs_packed_scalar="<<(scalar_ms/unpacked_ms)
                 <<",checksum="<<checksum(unpacked)<<"\n";
#if defined(__AVX2__)
        if(__builtin_cpu_supports("avx2")) {
            const double avx_ms=median_ms([&]{return gemm_fused_avx2(prepared);},reps);
            const auto avx=gemm_fused_avx2(prepared);
            if(avx!=ref) { std::cerr<<"INT4_AVX2_REFERENCE=FAIL dim="<<dim<<"\n"; return 5; }
            std::cout<<"GEMM,dim="<<dim<<",K="<<dim<<",kernel=fused_packed_avx2,median_ms="<<avx_ms
                     <<",MAC_s="<<(double(dim)*dim*dim/(avx_ms/1000.0))
                     <<",GOPS="<<(2.0*double(dim)*dim*dim/(avx_ms/1000.0)/1.0e9)
                     <<",speedup_vs_packed_scalar="<<(scalar_ms/avx_ms)
                     <<",speedup_vs_unpacked_i8="<<(unpacked_ms/avx_ms)
                     <<",checksum="<<checksum(avx)<<",correctness=PASS\n";
        } else std::cout<<"GEMM,dim="<<dim<<",kernel=fused_packed_avx2,status=SKIP_runtime_no_avx2\n";
#else
        std::cout<<"GEMM,dim="<<dim<<",kernel=fused_packed_avx2,status=SKIP_not_compiled_with_avx2\n";
#endif
    }
    std::cout<<"INT4_GEMM=PASS sink="<<g_sink<<"\n";
    return 0;
}
