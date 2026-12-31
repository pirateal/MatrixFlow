#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
struct Data {
    std::vector<std::uint8_t> a, b, op, y, carry;
    explicit Data(std::size_t n) : a(n), b(n), op(n), y(n), carry(n) {
        std::uint64_t s = 0x4d465f53494d4431ULL;
        auto next = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
        for (std::size_t i=0; i<n; ++i) {
            a[i] = static_cast<std::uint8_t>(next() & 15);
            b[i] = static_cast<std::uint8_t>(next() & 15);
            op[i] = static_cast<std::uint8_t>(next() & 3);
        }
    }
};
inline void scalar_one(std::uint8_t a, std::uint8_t b, std::uint8_t op,
                       std::uint8_t &y, std::uint8_t &c) {
    const unsigned sum = unsigned(a) + unsigned(b);
    c = static_cast<std::uint8_t>((op == 0) && (sum > 15));
    switch (op) {
        case 0: y = static_cast<std::uint8_t>(sum & 15); break;
        case 1: y = static_cast<std::uint8_t>(a ^ b); break;
        case 2: y = static_cast<std::uint8_t>(a & b); break;
        default: y = static_cast<std::uint8_t>(a | b); break;
    }
}
#if defined(__GNUC__)
__attribute__((noinline,optimize("no-tree-vectorize")))
#endif
void run_scalar(Data &d) {
    for (std::size_t i=0; i<d.a.size(); ++i)
        scalar_one(d.a[i], d.b[i], d.op[i], d.y[i], d.carry[i]);
}
void run_avx2(Data &d) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i fifteen = _mm256_set1_epi8(15);
    const __m256i one = _mm256_set1_epi8(1);
    const __m256i m0 = _mm256_setzero_si256();
    const __m256i m1 = _mm256_set1_epi8(1);
    const __m256i m2 = _mm256_set1_epi8(2);
    const __m256i m3 = _mm256_set1_epi8(3);
    const std::size_t n=d.a.size(), stop=n & ~std::size_t(31);
    for (std::size_t i=0; i<stop; i+=32) {
        const __m256i a=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d.a.data()+i));
        const __m256i b=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d.b.data()+i));
        const __m256i op=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d.op.data()+i));
        const __m256i sum=_mm256_add_epi8(a,b);
        const __m256i add=_mm256_and_si256(sum,fifteen);
        const __m256i x=_mm256_xor_si256(a,b);
        const __m256i aandb=_mm256_and_si256(a,b);
        const __m256i oorb=_mm256_or_si256(a,b);
        const __m256i is0=_mm256_cmpeq_epi8(op,m0);
        const __m256i is1=_mm256_cmpeq_epi8(op,m1);
        const __m256i is2=_mm256_cmpeq_epi8(op,m2);
        const __m256i is3=_mm256_cmpeq_epi8(op,m3);
        __m256i y=_mm256_or_si256(_mm256_and_si256(add,is0),_mm256_and_si256(x,is1));
        y=_mm256_or_si256(y,_mm256_and_si256(aandb,is2));
        y=_mm256_or_si256(y,_mm256_and_si256(oorb,is3));
        const __m256i gt15=_mm256_cmpgt_epi8(sum,fifteen);
        const __m256i carry=_mm256_and_si256(gt15,is0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d.y.data()+i),y);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d.carry.data()+i),_mm256_and_si256(carry,one));
    }
    for (std::size_t i=stop; i<n; ++i)
        scalar_one(d.a[i],d.b[i],d.op[i],d.y[i],d.carry[i]);
}
std::uint64_t hash(const Data& d) {
    std::uint64_t h=1469598103934665603ULL;
    for (std::size_t i=0;i<d.y.size();++i) { h^=d.y[i]; h*=1099511628211ULL; h^=d.carry[i]; h*=1099511628211ULL; }
    return h;
}
double median(std::vector<double> v) { std::sort(v.begin(),v.end()); return v[v.size()/2]; }
void bench(unsigned mib) {
    // Count the three read arrays and two write arrays in the reported footprint.
    const std::size_t n=(std::size_t(mib)*1024*1024)/5;
    Data d(n);
    run_scalar(d);
    const auto expected_y=d.y, expected_c=d.carry;
    std::vector<double> st, vt;
    for (int r=0;r<5;++r) {
        auto t=Clock::now(); run_scalar(d); auto e=Clock::now();
        st.push_back(std::chrono::duration<double>(e-t).count());
        t=Clock::now(); run_avx2(d); e=Clock::now();
        vt.push_back(std::chrono::duration<double>(e-t).count());
    }
    if (d.y!=expected_y || d.carry!=expected_c) throw std::runtime_error("AVX2 output differs from scalar oracle");
    const double sm=median(st), vm=median(vt);
    const auto h=hash(d);
    std::cout<<"working_set_mib="<<mib<<" lanes="<<n
             <<" scalar_Mlane_s="<<std::fixed<<std::setprecision(2)<<(n/sm/1e6)
             <<" avx2_Mlane_s="<<(n/vm/1e6)<<" speedup="<<(sm/vm)
             <<" checksum="<<h<<" exact=true\n";
}
}
int main() {
    try {
        std::cout<<"MatrixFlow conventional packed-byte ALU SIMD baseline; AVX2 32 lanes/vector\n";
        for (unsigned mib : {1u,4u,16u,32u}) bench(mib);
        return 0;
    } catch (const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }
}
