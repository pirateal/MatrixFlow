// 8x8 toroidal FP4 lattice: 64 nodes updated together in four bit planes.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
using U64=uint64_t;using P4=std::array<U64,4>;using Grid=std::array<uint8_t,64>;using Clock=std::chrono::steady_clock;
static inline U64 rol(U64 x,unsigned n){return (x<<n)|(x>>(64-n));}
static inline U64 east(U64 x){constexpr U64 lo=0x7f7f7f7f7f7f7f7fULL,hi=0x8080808080808080ULL;return ((x&lo)<<1)|((x&hi)>>7);}
static inline U64 west(U64 x){constexpr U64 lo=0x0101010101010101ULL,hi=0xfefefefefefefefeULL;return ((x&hi)>>1)|((x&lo)<<7);}
static inline P4 gf_mul(const P4&a,const P4&b){U64 p[7]={};for(int i=0;i<4;++i)for(int j=0;j<4;++j)p[i+j]^=a[i]&b[j];for(int k=6;k>=4;--k){U64 v=p[k];p[k-4]^=v;p[k-3]^=v;}return {p[0],p[1],p[2],p[3]};}
static inline P4 sbox(const P4&x){P4 x2=gf_mul(x,x),x4=gf_mul(x2,x2),x8=gf_mul(x4,x4),iv=gf_mul(gf_mul(x2,x4),x8);return {~iv[3],iv[0],iv[1],~iv[2]};}
static inline P4 step(const P4&s,const P4&in){
 P4 m{};for(int b=0;b<4;++b)m[b]=s[b]^rol(s[b],8)^rol(s[b],56)^east(s[b])^west(s[b])^in[b];return sbox(m);
}
static inline uint8_t gf(uint8_t a,uint8_t b){uint8_t o=0;for(int i=0;i<4;++i){if(b&1)o^=a;b>>=1;a<<=1;if(a&16)a^=0x13;}return o&15;}
static inline uint8_t sb(uint8_t x){uint8_t iv=0;if(x)for(uint8_t y=1;y<16;++y)if(gf(x,y)==1){iv=y;break;}return static_cast<uint8_t>((((iv<<1)|(iv>>3))^9)&15);}
static const std::array<uint8_t,16>& table(){static std::array<uint8_t,16>t{};static bool ok=false;if(!ok){for(int i=0;i<16;++i)t[i]=sb(i);ok=true;}return t;}
static inline P4 enc(const Grid&g){P4 p{};for(int i=0;i<64;++i)for(int b=0;b<4;++b)if(g[i]&(1<<b))p[b]|=U64(1)<<i;return p;}
static inline Grid dec(const P4&p){Grid g{};for(int i=0;i<64;++i)for(int b=0;b<4;++b)g[i]|=static_cast<uint8_t>(((p[b]>>i)&1)<<b);return g;}
static inline Grid scalar_step(const Grid&s,const Grid&in){Grid n{};const auto&t=table();for(int r=0;r<8;++r)for(int c=0;c<8;++c){int i=r*8+c;uint8_t m=s[i]^s[((r+7)%8)*8+c]^s[((r+1)%8)*8+c]^s[r*8+(c+7)%8]^s[r*8+(c+1)%8]^in[i];n[i]=t[m];}return n;}
static std::vector<P4> run_bits(const std::vector<P4>&s,const std::vector<P4>&in,int it){auto q=s;for(int t=0;t<it;++t)for(std::size_t i=0;i<q.size();++i)q[i]=step(q[i],in[i]);return q;}
static std::vector<Grid> run_scalar(const std::vector<Grid>&s,const std::vector<Grid>&in,int it){auto q=s;for(int t=0;t<it;++t)for(std::size_t i=0;i<q.size();++i)q[i]=scalar_step(q[i],in[i]);return q;}
static double med(std::vector<double>v){std::sort(v.begin(),v.end());return v[v.size()/2];}
template<class F>static double bench(F f,int reps){f();std::vector<double>v;for(int i=0;i<reps;++i){auto a=Clock::now();f();auto b=Clock::now();v.push_back(std::chrono::duration<double,std::milli>(b-a).count());}return med(v);}
int main(int argc,char**argv){
 std::size_t blocks=16384;int iters=8,reps=7;bool smoke=false;
 for(int i=1;i<argc;++i){std::string x=argv[i];if(x=="--smoke")smoke=true;else if(x=="--blocks"&&i+1<argc)blocks=std::strtoull(argv[++i],nullptr,10);else if(x=="--iterations"&&i+1<argc)iters=std::atoi(argv[++i]);else if(x=="--repeats"&&i+1<argc)reps=std::atoi(argv[++i]);}
 if(smoke){blocks=67;iters=5;reps=3;}if(!blocks||iters<1||reps<1)return 2;
 std::vector<Grid>gs(blocks),is(blocks);uint32_t seed=0x4d463244u;for(std::size_t q=0;q<blocks;++q)for(int i=0;i<64;++i){seed=seed*1664525u+1013904223u;gs[q][i]=(seed>>24)&15;seed=seed*1664525u+1013904223u;is[q][i]=(seed>>24)&15;}
 std::vector<P4>ps(blocks),pi(blocks);for(std::size_t q=0;q<blocks;++q){ps[q]=enc(gs[q]);pi[q]=enc(is[q]);}
 auto ref=run_scalar(gs,is,iters); auto got=run_bits(ps,pi,iters); for(std::size_t q=0;q<blocks;++q)if(dec(got[q])!=ref[q]){std::cerr<<"2D mismatch block "<<q<<"\n";return 3;}
 double st=bench([&](){volatile auto z=run_scalar(gs,is,iters);(void)z;},reps),bt=bench([&](){volatile auto z=run_bits(ps,pi,iters);(void)z;},reps);
 std::cout<<std::fixed<<std::setprecision(6)<<"{\"topology\":\"8x8_torus\",\"nodes\":"<<blocks*64<<",\"blocks\":"<<blocks<<",\"iterations\":"<<iters<<",\"exact_match\":true,\"scalar_ms\":"<<st<<",\"bitsliced_ms\":"<<bt<<",\"speedup\":"<<st/bt<<",\"state_bytes\":"<<blocks*32<<",\"byte_reference_state_bytes\":"<<blocks*64<<"}\n";
}
