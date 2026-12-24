// Fused 64-node nonlinear feedback ring using bit-sliced FP4 state.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
using U64=uint64_t; using P4=std::array<U64,4>; using Ring=std::array<uint8_t,64>; using Clock=std::chrono::steady_clock;
static inline P4 gfmul(const P4&a,const P4&b){
 U64 p[7]={}; for(int i=0;i<4;++i)for(int j=0;j<4;++j)p[i+j]^=a[i]&b[j];
 for(int k=6;k>=4;--k){U64 v=p[k];p[k-4]^=v;p[k-3]^=v;} return {p[0],p[1],p[2],p[3]};
}
static inline P4 sbox(const P4&x){
 P4 x2=gfmul(x,x),x4=gfmul(x2,x2),x8=gfmul(x4,x4),iv=gfmul(gfmul(x2,x4),x8);
 return {~iv[3],iv[0],iv[1],~iv[2]};
}
static inline U64 rol(U64 x,unsigned k){return (x<<k)|(x>>(64-k));}
static inline P4 step_bits(const P4&s,const P4&input){
 P4 mixed{};
 for(int b=0;b<4;++b)mixed[b]=s[b]^rol(s[b],1)^rol(s[b],7)^input[b];
 return sbox(mixed);
}
static inline uint8_t gfscalar(uint8_t a,uint8_t b){
 uint8_t o=0;for(int i=0;i<4;++i){if(b&1)o^=a;b>>=1;a<<=1;if(a&16)a^=0x13;}return o&15;
}
static inline uint8_t sbscalar(uint8_t x){
 uint8_t iv=0;if(x)for(uint8_t y=1;y<16;++y)if(gfscalar(x,y)==1){iv=y;break;}
 return static_cast<uint8_t>((((iv<<1)|(iv>>3))^9)&15);
}
static const std::array<uint8_t,16>& sbtable(){static std::array<uint8_t,16>t{};static bool ready=false;if(!ready){for(int i=0;i<16;++i)t[i]=sbscalar(i);ready=true;}return t;}
static inline P4 encode(const Ring&r){P4 p{};for(int i=0;i<64;++i)for(int b=0;b<4;++b)if(r[i]&(1<<b))p[b]|=U64(1)<<i;return p;}
static inline Ring decode(const P4&p){Ring r{};for(int i=0;i<64;++i)for(int b=0;b<4;++b)r[i]|=static_cast<uint8_t>(((p[b]>>i)&1)<<b);return r;}
static std::vector<P4> run_bits(const std::vector<P4>&initial,const std::vector<P4>&input,int iters){
 auto state=initial;for(int t=0;t<iters;++t)for(std::size_t i=0;i<state.size();++i)state[i]=step_bits(state[i],input[i]);return state;
}
static std::vector<Ring> run_scalar(const std::vector<Ring>&initial,const std::vector<Ring>&input,int iters){
 auto state=initial;const auto&lut=sbtable();
 for(int t=0;t<iters;++t)for(std::size_t q=0;q<state.size();++q){Ring next{};for(int i=0;i<64;++i){uint8_t mix=state[q][i]^state[q][(i+63)%64]^state[q][(i+57)%64]^input[q][i];next[i]=lut[mix];}state[q]=next;}
 return state;
}
static double med(std::vector<double>v){std::sort(v.begin(),v.end());return v[v.size()/2];}
template<class F>static double bench(F f,int n){f();std::vector<double>v;for(int i=0;i<n;++i){auto a=Clock::now();f();auto b=Clock::now();v.push_back(std::chrono::duration<double,std::milli>(b-a).count());}return med(v);}
int main(int argc,char**argv){
 std::size_t blocks=16384;int iters=8,reps=7;bool smoke=false;
 for(int i=1;i<argc;++i){std::string s=argv[i];if(s=="--smoke")smoke=true;else if(s=="--blocks"&&i+1<argc)blocks=std::strtoull(argv[++i],nullptr,10);else if(s=="--iterations"&&i+1<argc)iters=std::atoi(argv[++i]);else if(s=="--repeats"&&i+1<argc)reps=std::atoi(argv[++i]);}
 if(smoke){blocks=67;iters=5;reps=3;}if(!blocks||iters<1||reps<1)return 2;
 std::vector<Ring> si(blocks),in(blocks);uint32_t seed=0x4d464c54u;
 for(std::size_t q=0;q<blocks;++q)for(int i=0;i<64;++i){seed=seed*1664525u+1013904223u;si[q][i]=(seed>>24)&15;seed=seed*1664525u+1013904223u;in[q][i]=(seed>>24)&15;}
 std::vector<P4> pi(blocks),pin(blocks);for(std::size_t q=0;q<blocks;++q){pi[q]=encode(si[q]);pin[q]=encode(in[q]);}
 auto ref=run_scalar(si,in,iters);auto got=run_bits(pi,pin,iters);
 for(std::size_t q=0;q<blocks;++q)if(decode(got[q])!=ref[q]){std::cerr<<"feedback mismatch at block "<<q<<"\n";return 3;}
 double st=bench([&](){volatile auto x=run_scalar(si,in,iters);(void)x;},reps);
 double bt=bench([&](){volatile auto x=run_bits(pi,pin,iters);(void)x;},reps);
 std::cout<<std::fixed<<std::setprecision(6)<<"{\"nodes\":"<<blocks*64<<",\"blocks\":"<<blocks<<",\"iterations\":"<<iters<<",\"exact_match\":true,\"scalar_ms\":"<<st<<",\"bitsliced_ms\":"<<bt<<",\"speedup\":"<<st/bt<<",\"state_bytes\":"<<blocks*32<<",\"byte_reference_state_bytes\":"<<blocks*64<<"}\n";
}
