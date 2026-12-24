// Pass 11: globally connected 2D torus, stored as 8x8 bit-sliced tiles.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
using U64=uint64_t; using P4=std::array<U64,4>; using Grid=std::array<uint8_t,64>; using Clock=std::chrono::steady_clock;
static constexpr U64 LOW=0x0101010101010101ULL, RIGHT=0x8080808080808080ULL;
static constexpr U64 TOP=0xffULL, BOTTOM=0xff00000000000000ULL;
static inline U64 rol(U64 x,unsigned n){return (x<<n)|(x>>(64-n));}
static inline U64 east_in(U64 x){return ((x&~RIGHT)<<1)|((x&RIGHT)>>7);}
static inline U64 west_in(U64 x){return ((x&~LOW)>>1)|((x&LOW)<<7);}
static inline P4 gf_mul(const P4&a,const P4&b){U64 p[7]={};for(int i=0;i<4;++i)for(int j=0;j<4;++j)p[i+j]^=a[i]&b[j];for(int k=6;k>=4;--k){U64 v=p[k];p[k-4]^=v;p[k-3]^=v;}return {p[0],p[1],p[2],p[3]};}
static inline P4 sbox(const P4&x){P4 x2=gf_mul(x,x),x4=gf_mul(x2,x2),x8=gf_mul(x4,x4),iv=gf_mul(gf_mul(x2,x4),x8);return {~iv[3],iv[0],iv[1],~iv[2]};}
static inline P4 step(const P4&s,const P4&n,const P4&so,const P4&e,const P4&w,const P4&in){
 P4 m{};
 for(int b=0;b<4;++b){
  U64 north=(rol(s[b],8)&~TOP)|(n[b]>>56);
  U64 south=(rol(s[b],56)&~BOTTOM)|((so[b]&TOP)<<56);
  U64 east=(east_in(s[b])&~LOW)|((w[b]&RIGHT)>>7);
  U64 west=(west_in(s[b])&~RIGHT)|((e[b]&LOW)<<7);
  m[b]=s[b]^north^south^east^west^in[b];
 }
 return sbox(m);
}
static inline uint8_t gf(uint8_t a,uint8_t b){uint8_t o=0;for(int i=0;i<4;++i){if(b&1)o^=a;b>>=1;a<<=1;if(a&16)a^=0x13;}return o&15;}
static inline uint8_t sb(uint8_t x){uint8_t iv=0;if(x)for(uint8_t y=1;y<16;++y)if(gf(x,y)==1){iv=y;break;}return static_cast<uint8_t>((((iv<<1)|(iv>>3))^9)&15);}
static const std::array<uint8_t,16>& table(){static std::array<uint8_t,16>t{};static bool ok=false;if(!ok){for(int i=0;i<16;++i)t[i]=sb(i);ok=true;}return t;}
static inline P4 enc(const Grid&g){P4 p{};for(int i=0;i<64;++i)for(int b=0;b<4;++b)if(g[i]&(1<<b))p[b]|=U64(1)<<i;return p;}
static inline Grid dec(const P4&p){Grid g{};for(int i=0;i<64;++i)for(int b=0;b<4;++b)g[i]|=static_cast<uint8_t>(((p[b]>>i)&1)<<b);return g;}
static std::vector<P4> run_bits(const std::vector<P4>&src,const std::vector<P4>&in,int side,int it){
 auto q=src;const int count=side*side;
 for(int t=0;t<it;++t){std::vector<P4>next(count);
  for(int ty=0;ty<side;++ty)for(int tx=0;tx<side;++tx){int i=ty*side+tx,ni=((ty+side-1)%side)*side+tx,si=((ty+1)%side)*side+tx,wi=ty*side+(tx+side-1)%side,ei=ty*side+(tx+1)%side;
   next[i]=step(q[i],q[ni],q[si],q[ei],q[wi],in[i]);
  }q.swap(next);
 }return q;
}
static std::vector<Grid> run_scalar(const std::vector<Grid>&src,const std::vector<Grid>&in,int side,int it){
 auto q=src;const int width=side*8;const auto&lut=table();
 for(int t=0;t<it;++t){std::vector<Grid>next(side*side);
  for(int ty=0;ty<side;++ty)for(int tx=0;tx<side;++tx){int tile=ty*side+tx;
   for(int r=0;r<8;++r)for(int c=0;c<8;++c){int gy=ty*8+r,gx=tx*8+c,i=r*8+c;
    auto at=[&](int y,int x)->uint8_t{y=(y+width)%width;x=(x+width)%width;return q[(y/8)*side+(x/8)][(y%8)*8+(x%8)];};
    uint8_t m=q[tile][i]^at(gy-1,gx)^at(gy+1,gx)^at(gy,gx-1)^at(gy,gx+1)^in[tile][i];
    next[tile][i]=lut[m];
   }
  }q.swap(next);
 }return q;
}
static double med(std::vector<double>v){std::sort(v.begin(),v.end());return v[v.size()/2];}
template<class F>static double bench(F f,int reps){f();std::vector<double>v;for(int i=0;i<reps;++i){auto a=Clock::now();f();auto b=Clock::now();v.push_back(std::chrono::duration<double,std::milli>(b-a).count());}return med(v);}
int main(int argc,char**argv){
 int side=16,iters=8,reps=7;bool smoke=false;
 for(int i=1;i<argc;++i){std::string x=argv[i];if(x=="--smoke")smoke=true;else if(x=="--tiles"&&i+1<argc)side=std::atoi(argv[++i]);else if(x=="--iterations"&&i+1<argc)iters=std::atoi(argv[++i]);else if(x=="--repeats"&&i+1<argc)reps=std::atoi(argv[++i]);}
 if(smoke){side=3;iters=4;reps=3;}if(side<2||iters<1||reps<1)return 2;
 int count=side*side;std::vector<Grid>gs(count),is(count);uint32_t seed=0x4d463231u;
 for(int q=0;q<count;++q)for(int i=0;i<64;++i){seed=seed*1664525u+1013904223u;gs[q][i]=(seed>>24)&15;seed=seed*1664525u+1013904223u;is[q][i]=(seed>>24)&15;}
 std::vector<P4>ps(count),pi(count);for(int q=0;q<count;++q){ps[q]=enc(gs[q]);pi[q]=enc(is[q]);}
 auto ref=run_scalar(gs,is,side,iters);auto got=run_bits(ps,pi,side,iters);
 for(int q=0;q<count;++q)if(dec(got[q])!=ref[q]){std::cerr<<"global mesh mismatch tile "<<q<<"\n";return 3;}
 double st=bench([&](){volatile auto z=run_scalar(gs,is,side,iters);(void)z;},reps);
 double bt=bench([&](){volatile auto z=run_bits(ps,pi,side,iters);(void)z;},reps);
 std::cout<<std::fixed<<std::setprecision(6)<<"{\"topology\":\"globally_connected_tiled_2d_torus\",\"tiles_per_axis\":"<<side<<",\"tile_size\":8,\"nodes\":"<<count*64<<",\"iterations\":"<<iters<<",\"exact_match\":true,\"scalar_ms\":"<<st<<",\"bitsliced_ms\":"<<bt<<",\"speedup\":"<<st/bt<<",\"state_bytes\":"<<count*32<<",\"byte_reference_state_bytes\":"<<count*64<<"}\n";
}
