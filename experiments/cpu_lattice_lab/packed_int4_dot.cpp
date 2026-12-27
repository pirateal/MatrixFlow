// MatrixFlow CPU lattice lab: exact packed signed-INT4 dot products.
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
static inline int8_t s4(uint8_t x) { x &= 15; return int8_t(x >= 8 ? int(x)-16 : int(x)); }
static inline int8_t nib(const std::vector<uint8_t>& p,size_t i) { uint8_t b=p[i>>1]; return s4((i&1)?b>>4:b); }
static int64_t scalar(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,size_t n) {
 int64_t s=0;
 for(size_t i=0;i<n;++i) s+=int32_t(nib(a,i))*int32_t(nib(b,i));
 return s;
}
#ifdef MF_AVX2
static inline __m128i sx(__m128i x) {
 const __m128i seven=_mm_set1_epi8(7), sixteen=_mm_set1_epi8(16);
 return _mm_sub_epi8(x,_mm_and_si128(_mm_cmpgt_epi8(x,seven),sixteen));
}
static inline int32_t reduce8(__m256i v) {
 alignas(32) int32_t a[8]; _mm256_store_si256((__m256i*)a,v);
 int32_t s=0; for(int x:a)s+=x; return s;
}
static int64_t avx2(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,size_t n) {
 const __m128i mask=_mm_set1_epi8(15); const __m256i ones=_mm256_set1_epi16(1); int64_t sum=0; size_t i=0;
 for(;i+32<=n;i+=32) {
  __m128i ap=_mm_loadu_si128((const __m128i*)(a.data()+i/2)), bp=_mm_loadu_si128((const __m128i*)(b.data()+i/2));
  __m128i al=_mm_and_si128(ap,mask), ah=_mm_and_si128(_mm_srli_epi16(ap,4),mask);
  __m128i bl=_mm_and_si128(bp,mask), bh=_mm_and_si128(_mm_srli_epi16(bp,4),mask);
  __m128i a0=sx(_mm_unpacklo_epi8(al,ah)), a1=sx(_mm_unpackhi_epi8(al,ah));
  __m128i b0=sx(_mm_unpacklo_epi8(bl,bh)), b1=sx(_mm_unpackhi_epi8(bl,bh));
  __m256i p0=_mm256_mullo_epi16(_mm256_cvtepi8_epi16(a0),_mm256_cvtepi8_epi16(b0));
  __m256i p1=_mm256_mullo_epi16(_mm256_cvtepi8_epi16(a1),_mm256_cvtepi8_epi16(b1));
  sum+=reduce8(_mm256_madd_epi16(p0,ones));
  sum+=reduce8(_mm256_madd_epi16(p1,ones));
 }
 for(;i<n;++i) sum+=int32_t(nib(a,i))*int32_t(nib(b,i));
 return sum;
}
#endif
static std::vector<uint8_t> data(size_t n,uint32_t seed) {
 std::mt19937 g(seed); std::vector<uint8_t> v(n); for(auto& x:v)x=uint8_t(g()); return v;
}
template<class F> static double bench(F f,int reps,int64_t& out) {
 std::vector<double> t;
 for(int i=0;i<reps;++i){auto a=std::chrono::steady_clock::now();out=f();auto b=std::chrono::steady_clock::now();t.push_back(std::chrono::duration<double,std::milli>(b-a).count());}
 std::sort(t.begin(),t.end()); return t[t.size()/2];
}
int main(int argc,char** argv) {
 size_t n=argc>1?std::strtoull(argv[1],nullptr,10):(1u<<20); int reps=argc>2?std::max(3,std::atoi(argv[2])):9;
 if(n<32||n%2){std::cerr<<"N must be even and >=32\n";return 2;}
 auto a=data(n/2,12345),b=data(n/2,67890); int64_t ref=scalar(a,b,n),r=0;
 double sm=bench([&]{return scalar(a,b,n);},reps,r); if(r!=ref)return 3;
 std::cout<<"engine=scalar_packed_int4 n="<<n<<" median_ms="<<sm<<" result="<<r<<"\n";
#ifdef MF_AVX2
 double vm=bench([&]{return avx2(a,b,n);},reps,r);
 if(r!=ref){std::cerr<<"AVX2 mismatch ref="<<ref<<" got="<<r<<"\n";return 4;}
 std::cout<<"engine=avx2_packed_int4 n="<<n<<" median_ms="<<vm<<" result="<<r<<" speedup="<<sm/vm<<"\n";
#else
 std::cout<<"engine=avx2_packed_int4 status=not_built\n";
#endif
 std::cout<<"correctness=PASS\n"; return 0;
}