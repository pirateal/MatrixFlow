// Pass 18: controlled same-process comparison of scalar, AVX2, and
// bit-sliced end-to-end execution on identical weighted 4D FP4 inputs.
#define main pass14_kernel_benchmark_main
#include "fp4_weighted_4d_mesh.cpp"
#undef main
#include <immintrin.h>

static uint64_t sink18=0;
static uint64_t checksum18(const std::vector<Grid>&v){uint64_t s=0;for(const auto&g:v)for(uint8_t x:g)s=(s*1315423911u)^x;return s;}
static inline __m256i gf16_mul_const_avx2_18(__m256i x,int coefficient){
 const __m256i zero=_mm256_setzero_si256(),one=_mm256_set1_epi8(1),three=_mm256_set1_epi8(3),mask15=_mm256_set1_epi8(15);
 __m256i out=zero;
 for(int bit=0;bit<4;++bit){if(coefficient&(1<<bit))out=_mm256_xor_si256(out,x);
  __m256i top=_mm256_and_si256(x,_mm256_set1_epi8(8));
  __m256i high=_mm256_and_si256(_mm256_srli_epi16(top,3),one);
  __m256i reduction=_mm256_and_si256(_mm256_sub_epi8(zero,high),three);
  x=_mm256_xor_si256(_mm256_and_si256(_mm256_slli_epi16(x,1),mask15),reduction);}
 return out;
}
static inline __m256i sbox_avx2_18(__m256i x){
 alignas(32) static uint8_t lut[32];static bool ready=false;
 if(!ready){const auto&t=table();for(int i=0;i<32;++i)lut[i]=t[i&15];ready=true;}
 return _mm256_shuffle_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(lut)),x);
}
static std::vector<Grid> run_avx2_18(const std::vector<Grid>&src,const std::vector<Grid>&in,int side,int iterations){
 auto q=src;const int dims[4]={2*side,2*side,4*side,4*side};
 for(int step=0;step<iterations;++step){std::vector<Grid>next(q.size());
  for(int ta=0;ta<side;++ta)for(int tb=0;tb<side;++tb)for(int tc=0;tc<side;++tc)for(int td=0;td<side;++td){
   const int tile=tile_index(ta,tb,tc,td,side);alignas(32) uint8_t neighbours[8][64];
   for(int a=0;a<2;++a)for(int b=0;b<2;++b)for(int c=0;c<4;++c)for(int d=0;d<4;++d){
    const int ga=ta*2+a,gb=tb*2+b,gc=tc*4+c,gd=td*4+d,li=a*32+b*16+c*4+d;
    int coords[8][4]={{ga-1,gb,gc,gd},{ga+1,gb,gc,gd},{ga,gb-1,gc,gd},{ga,gb+1,gc,gd},{ga,gb,gc-1,gd},{ga,gb,gc+1,gd},{ga,gb,gc,gd-1},{ga,gb,gc,gd+1}};
    for(int dir=0;dir<8;++dir){int aa=(coords[dir][0]+dims[0])%dims[0],bb=(coords[dir][1]+dims[1])%dims[1],cc=(coords[dir][2]+dims[2])%dims[2],dd=(coords[dir][3]+dims[3])%dims[3];
     int nt=tile_index(aa/2,bb/2,cc/4,dd/4,side),ni=(aa%2)*32+(bb%2)*16+(cc%4)*4+(dd%4);neighbours[dir][li]=q[nt][ni];}}
   for(int base=0;base<64;base+=32){__m256i v=_mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q[tile].data()+base)),_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in[tile].data()+base)));
    for(int dir=0;dir<8;++dir){__m256i n=_mm256_load_si256(reinterpret_cast<const __m256i*>(neighbours[dir]+base));v=_mm256_xor_si256(v,gf16_mul_const_avx2_18(n,coefficient(ta,tb,tc,td,dir)));}
    v=sbox_avx2_18(v);_mm256_storeu_si256(reinterpret_cast<__m256i*>(next[tile].data()+base),v);}}
  q.swap(next);}return q;
}
static std::vector<Grid> run_bits_e2e_18(const std::vector<Grid>&g,const std::vector<Grid>&in,int side,int it,const Masks&m){
 std::vector<P4>p(g.size()),pi(g.size());for(size_t i=0;i<g.size();++i){p[i]=enc(g[i]);pi[i]=enc(in[i]);}
 auto packed=run_bits(p,pi,side,it,m);std::vector<Grid>out(g.size());for(size_t i=0;i<g.size();++i)out[i]=dec(packed[i]);return out;
}
static double median18(std::vector<double>v){std::sort(v.begin(),v.end());return v[v.size()/2];}
int main(int argc,char**argv){
 int side=12,iters=8,reps=9;bool smoke=false;
 for(int i=1;i<argc;++i){std::string x=argv[i];if(x=="--smoke")smoke=true;else if(x=="--tiles"&&i+1<argc)side=std::atoi(argv[++i]);else if(x=="--iterations"&&i+1<argc)iters=std::atoi(argv[++i]);else if(x=="--repeats"&&i+1<argc)reps=std::atoi(argv[++i]);}
 if(smoke){side=2;iters=2;reps=3;}if(side<2||iters<1||reps<3)return 2;
 if(!__builtin_cpu_supports("avx2")){std::cerr<<"AVX2 unavailable\n";return 4;}
 const int count=side*side*side*side;std::vector<Grid>g(count),in(count);uint32_t seed=0x4d463432u;
 for(int q=0;q<count;++q)for(int i=0;i<64;++i){seed=seed*1664525u+1013904223u;g[q][i]=(seed>>24)&15;seed=seed*1664525u+1013904223u;in[q][i]=(seed>>24)&15;}
 init_mul();Masks masks;
 auto scalar=[&](){auto z=run_scalar(g,in,side,iters);sink18+=checksum18(z);return z;};
 auto avx=[&](){auto z=run_avx2_18(g,in,side,iters);sink18+=checksum18(z);return z;};
 auto bits=[&](){auto z=run_bits_e2e_18(g,in,side,iters,masks);sink18+=checksum18(z);return z;};
 auto expected=scalar(),a=avx(),b=bits();if(a!=expected||b!=expected){std::cerr<<"three-way exactness mismatch\n";return 3;}
 // Warm all variants, then rotate order each round to reduce systematic drift.
 scalar();avx();bits();std::vector<double>ts,ta,tb;
 for(int r=0;r<reps;++r){int order=r%3;for(int k=0;k<3;++k){int which=(order+k)%3;auto start=Clock::now();if(which==0)scalar();else if(which==1)avx();else bits();auto stop=Clock::now();double ms=std::chrono::duration<double,std::milli>(stop-start).count();(which==0?ts:(which==1?ta:tb)).push_back(ms);}}
 double sm=median18(ts),am=median18(ta),bm=median18(tb);
 std::cout<<std::fixed<<std::setprecision(6)<<"{\"experiment\":\"pass18_same_process_three_way\",\"tiles_per_axis\":"<<side<<",\"nodes\":"<<count*64<<",\"iterations\":"<<iters<<",\"repeats\":"<<reps<<",\"exact_match\":true,\"scalar_byte_ms\":"<<sm<<",\"avx2_byte_ms\":"<<am<<",\"bitsliced_end_to_end_ms\":"<<bm<<",\"scalar_over_avx2\":"<<sm/am<<",\"avx2_over_bitsliced_e2e\":"<<am/bm<<",\"scalar_over_bitsliced_e2e\":"<<sm/bm<<",\"packed_state_bytes\":"<<count*32<<",\"byte_state_bytes\":"<<count*64<<",\"checksum\":"<<sink18<<"}\n";
}
