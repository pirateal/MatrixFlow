// MatrixFlow CPU lab: stage packed INT4 tiles once and reuse each decoded value
// across the opposite tile dimension. A is [M,K], B^T is [N,K].
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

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
static std::vector<int32_t> staged_gemm(
    const std::vector<uint8_t>& a, const std::vector<uint8_t>& bt,
    size_t n, size_t tile_m, size_t tile_n, size_t tile_k) {
    std::vector<int32_t> c(n*n,0);
    std::vector<int8_t> at(tile_m*tile_k), btt(tile_n*tile_k);
    std::vector<int32_t> accum(tile_m*tile_n);
    for (size_t ii=0;ii<n;ii+=tile_m) {
      const size_t im=std::min(tile_m,n-ii);
      for (size_t jj=0;jj<n;jj+=tile_n) {
        const size_t jn=std::min(tile_n,n-jj);
        std::fill(accum.begin(),accum.end(),0);
        for (size_t kk=0;kk<n;kk+=tile_k) {
          const size_t kn=std::min(tile_k,n-kk);
          // Decode each active A/B value once per output tile.
          for(size_t i=0;i<im;++i)
            for(size_t q=0;q<kn;++q) at[i*tile_k+q]=get4(a,(ii+i)*n+kk+q);
          for(size_t j=0;j<jn;++j)
            for(size_t q=0;q<kn;++q) btt[j*tile_k+q]=get4(bt,(jj+j)*n+kk+q);
          // Reuse decoded A across tile_n outputs and B across tile_m outputs.
          for(size_t i=0;i<im;++i)
            for(size_t j=0;j<jn;++j) {
              int32_t sum=accum[i*tile_n+j];
              for(size_t q=0;q<kn;++q)
                sum += int32_t(at[i*tile_k+q])*int32_t(btt[j*tile_k+q]);
              accum[i*tile_n+j]=sum;
            }
        }
        for(size_t i=0;i<im;++i)
          for(size_t j=0;j<jn;++j) c[(ii+i)*n+jj+j]=accum[i*tile_n+j];
      }
    }
    return c;
}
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
    auto a=make_data(n*n,771), bt=make_data(n*n,992);
    auto ref=packed_reference(a,bt,n);
    const double base=median_ms([&]{return packed_reference(a,bt,n);},reps);
    std::cout<<"engine=packed_reference n="<<n<<" median_ms="<<base<<"\n";
    for(size_t tm:{size_t(2),size_t(4),size_t(8)}) {
      for(size_t tn:{size_t(2),size_t(4),size_t(8)}) {
        const double ms=median_ms([&]{return staged_gemm(a,bt,n,tm,tn,32);},reps);
        auto got=staged_gemm(a,bt,n,tm,tn,32);
        if(got!=ref){std::cerr<<"mismatch tile_m="<<tm<<" tile_n="<<tn<<"\n";return 3;}
        std::cout<<"engine=staged_decode_reuse tile_m="<<tm<<" tile_n="<<tn
                 <<" tile_k=32 median_ms="<<ms<<" speedup="<<base/ms
                 <<" correctness=PASS\n";
      }
    }
    std::cout<<"correctness=PASS outputs="<<ref.size()<<"\n";
    return 0;
}
