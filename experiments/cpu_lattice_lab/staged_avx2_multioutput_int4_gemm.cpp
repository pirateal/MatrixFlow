// MatrixFlow CPU lab: staged INT4 GEMM with AVX2 lanes mapped across outputs.
// A is [M,K], B^T is [N,K]. B is staged q-major so each AVX2 vector
// contains eight output columns for one reduction coordinate.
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

static inline int8_t s4(uint8_t x) {
    x &= 15;
    return static_cast<int8_t>(x >= 8 ? int(x) - 16 : int(x));
}
static inline int8_t get4(const std::vector<uint8_t>& p, size_t i) {
    const uint8_t b = p[i >> 1];
    return s4((i & 1) ? (b >> 4) : b);
}
static std::vector<uint8_t> make_data(size_t count, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> out((count + 1) / 2);
    for (size_t i = 0; i < count; i += 2) {
        const uint8_t lo = uint8_t(rng()) & 15;
        const uint8_t hi = i + 1 < count ? uint8_t(rng()) & 15 : 0;
        out[i / 2] = uint8_t(lo | (hi << 4));
    }
    return out;
}
static std::vector<int32_t> packed_reference(
    const std::vector<uint8_t>& a, const std::vector<uint8_t>& bt, size_t n) {
    std::vector<int32_t> c(n*n, 0);
    for (size_t i=0;i<n;++i) for (size_t j=0;j<n;++j) {
        int32_t sum=0;
        for (size_t q=0;q<n;++q)
            sum += int32_t(get4(a,i*n+q))*int32_t(get4(bt,j*n+q));
        c[i*n+j]=sum;
    }
    return c;
}
static std::vector<int32_t> staged_scalar(
    const std::vector<uint8_t>& a, const std::vector<uint8_t>& bt,
    size_t n, size_t tile_m, size_t tile_k) {
    constexpr size_t TN=8;
    std::vector<int32_t> c(n*n,0);
    std::vector<int8_t> at(tile_m*tile_k), bq(tile_k*TN);
    for(size_t ii=0;ii<n;ii+=tile_m) {
        const size_t im=std::min(tile_m,n-ii);
        for(size_t jj=0;jj<n;jj+=TN) {
            const size_t jn=std::min(TN,n-jj);
            std::vector<int32_t> acc(im*TN,0);
            for(size_t kk=0;kk<n;kk+=tile_k) {
                const size_t kn=std::min(tile_k,n-kk);
                for(size_t i=0;i<im;++i)
                    for(size_t q=0;q<kn;++q)
                        at[i*tile_k+q]=get4(a,(ii+i)*n+kk+q);
                for(size_t q=0;q<kn;++q)
                    for(size_t j=0;j<jn;++j)
                        bq[q*TN+j]=get4(bt,(jj+j)*n+kk+q);
                for(size_t i=0;i<im;++i)
                    for(size_t q=0;q<kn;++q) {
                        const int32_t av=at[i*tile_k+q];
                        for(size_t j=0;j<jn;++j)
                            acc[i*TN+j]+=av*int32_t(bq[q*TN+j]);
                    }
            }
            for(size_t i=0;i<im;++i)
                for(size_t j=0;j<jn;++j)
                    c[(ii+i)*n+jj+j]=acc[i*TN+j];
        }
    }
    return c;
}
#ifdef MF_AVX2
static std::vector<int32_t> staged_avx2(
    const std::vector<uint8_t>& a, const std::vector<uint8_t>& bt,
    size_t n, size_t tile_m, size_t tile_k) {
    constexpr size_t TN=8;
    std::vector<int32_t> c(n*n,0);
    std::vector<int8_t> at(tile_m*tile_k), bq(tile_k*TN);
    alignas(32) int32_t out[TN];
    for(size_t ii=0;ii<n;ii+=tile_m) {
        const size_t im=std::min(tile_m,n-ii);
        for(size_t jj=0;jj<n;jj+=TN) {
            const size_t jn=std::min(TN,n-jj);
            __m256i acc[8];
            for(size_t i=0;i<im;++i) acc[i]=_mm256_setzero_si256();
            for(size_t kk=0;kk<n;kk+=tile_k) {
                const size_t kn=std::min(tile_k,n-kk);
                for(size_t i=0;i<im;++i)
                    for(size_t q=0;q<kn;++q)
                        at[i*tile_k+q]=get4(a,(ii+i)*n+kk+q);
                for(size_t q=0;q<kn;++q) {
                    for(size_t j=0;j<TN;++j)
                        bq[q*TN+j]=(j<jn)?get4(bt,(jj+j)*n+kk+q):0;
                }
                for(size_t i=0;i<im;++i) {
                    for(size_t q=0;q<kn;++q) {
                        const __m128i packed=_mm_loadl_epi64(
                            reinterpret_cast<const __m128i*>(bq.data()+q*TN));
                        const __m256i bv=_mm256_cvtepi8_epi32(packed);
                        const __m256i av=_mm256_set1_epi32(int32_t(at[i*tile_k+q]));
                        acc[i]=_mm256_add_epi32(acc[i],_mm256_mullo_epi32(av,bv));
                    }
                }
            }
            for(size_t i=0;i<im;++i) {
                _mm256_store_si256(reinterpret_cast<__m256i*>(out),acc[i]);
                for(size_t j=0;j<jn;++j)c[(ii+i)*n+jj+j]=out[j];
            }
        }
    }
    return c;
}
#endif
static volatile int32_t sink=0;
template<class F> static double median_ms(F fn,int reps) {
    std::vector<double> t;
    for(int r=0;r<reps;++r) {
        auto a=std::chrono::steady_clock::now();
        auto v=fn(); sink=v.empty()?0:(v.front()^v.back());
        auto b=std::chrono::steady_clock::now();
        t.push_back(std::chrono::duration<double,std::milli>(b-a).count());
    }
    std::sort(t.begin(),t.end()); return t[t.size()/2];
}
int main(int argc,char**argv) {
    const size_t n=argc>1?std::strtoull(argv[1],nullptr,10):128;
    const int reps=argc>2?std::max(3,std::atoi(argv[2])):5;
    if(n<32||n%32){std::cerr<<"N must be >=32 and divisible by 32\n";return 2;}
#ifndef MF_AVX2
    std::cout<<"status=not_built_avx2\n"; return 0;
#else
    if(!__builtin_cpu_supports("avx2")) {
        std::cerr<<"CPU does not support AVX2\n"; return 77;
    }
    auto a=make_data(n*n,1771), bt=make_data(n*n,1992);
    auto ref=packed_reference(a,bt,n);
    const double packed=median_ms([&]{return packed_reference(a,bt,n);},reps);
    std::cout<<"engine=packed_reference n="<<n<<" median_ms="<<packed<<"\n";
    for(size_t tm:{size_t(2),size_t(4),size_t(8)}) for(size_t tk:{size_t(32),size_t(64)}) {
        auto scalar=staged_scalar(a,bt,n,tm,tk);
        if(scalar!=ref){std::cerr<<"scalar mismatch tile_m="<<tm<<" tile_k="<<tk<<"\n";return 3;}
        auto simd=staged_avx2(a,bt,n,tm,tk);
        if(simd!=ref){std::cerr<<"AVX2 mismatch tile_m="<<tm<<" tile_k="<<tk<<"\n";return 4;}
        const double sm=median_ms([&]{return staged_scalar(a,bt,n,tm,tk);},reps);
        const double vm=median_ms([&]{return staged_avx2(a,bt,n,tm,tk);},reps);
        std::cout<<"tile_m="<<tm<<" tile_n=8 tile_k="<<tk
                 <<" scalar_staged_ms="<<sm<<" avx2_staged_ms="<<vm
                 <<" avx2_vs_scalar="<<sm/vm<<" packed_vs_avx2="<<packed/vm
                 <<" correctness=PASS\n";
    }
    std::cout<<"correctness=PASS outputs="<<ref.size()<<"\n";
    return 0;
#endif
}
