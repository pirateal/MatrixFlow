// Pass 12: globally connected 3D torus, 4x4x4 nodes per four-plane tile.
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
static constexpr U64 X0=0x1111111111111111ULL,X3=0x8888888888888888ULL;
static constexpr U64 Y0=0x000f000f000f000fULL,Y3=0xf000f000f000f000ULL;
static constexpr U64 Z0=0x000000000000ffffULL,Z3=0xffff000000000000ULL;
static inline P4 gf_mul(const P4&a,const P4&b){U64 p[7]={};for(int i=0;i<4;++i)for(int j=0;j<4;++j)p[i+j]^=a[i]&b[j];for(int k=6;k>=4;--k){U64 v=p[k];p[k-4]^=v;p[k-3]^=v;}return {p[0],p[1],p[2],p[3]};}
static inline P4 sbox(const P4&x){P4 x2=gf_mul(x,x),x4=gf_mul(x2,x2),x8=gf_mul(x4,x4),iv=gf_mul(gf_mul(x2,x4),x8);return {~iv[3],iv[0],iv[1],~iv[2]};}
static inline P4 step(const P4&s,const P4&xm,const P4&xp,const P4&ym,const P4&yp,const P4&zm,const P4&zp,const P4&in){
 P4 m{};for(int b=0;b<4;++b){
  U64 nx=((s[b]&~X3)<<1)|((xm[b]&X3)>>3),px=((s[b]&~X0)>>1)|((xp[b]&X0)<<3);
  U64 ny=((s[b]&~Y3)<<4)|((ym[b]&Y3)>>12),py=((s[b]&~Y0)>>4)|((yp[b]&Y0)<<12);
  U64 nz=((s[b]&~Z3)<<16)|((zm[b]&Z3)>>48),pz=((s[b]&~Z0)>>16)|((zp[b]&Z0)<<48);
  m[b]=s[b]^nx^px^ny^py^nz^pz^in[b];
 }return sbox(m);
}
static inline uint8_t gf(uint8_t a,uint8_t b){uint8_t o=0;for(int i=0;i<4;++i){if(b&1)o^=a;b>>=1;a<<=1;if(a&16)a^=0x13;}return o&15;}
static inline uint8_t sb(uint8_t x){uint8_t iv=0;if(x)for(uint8_t y=1;y<16;++y)if(gf(x,y)==1){iv=y;break;}return static_cast<uint8_t>((((iv<<1)|(iv>>3))^9)&15);}
static const std::array<uint8_t,16>& table(){static std::array<uint8_t,16>t{};static bool ok=false;if(!ok){for(int i=0;i<16;++i)t[i]=sb(i);ok=true;}return t;}
static inline P4 enc(const Grid&g){P4 p{};for(int i=0;i<64;++i)for(int b=0;b<4;++b)if(g[i]&(1<<b))p[b]|=U64(1)<<i;return p;}
static inline Grid dec(const P4&p){Grid g{};for(int i=0;i<64;++i)for(int b=0;b<4;++b)g[i]|=static_cast<uint8_t>(((p[b]>>i)&1)<<b);return g;}
static std::vector<P4> run_bits(const std::vector<P4>&src,const std::vector<P4>&in,int side,int it){
 auto q=src;for(int t=0;t<it;++t){std::vector<P4>next(q.size());
  for(int tz=0;tz<side;++tz)for(int ty=0;ty<side;++ty)for(int tx=0;tx<side;++tx){
   int i=(tz*side+ty)*side+tx,xm=(tz*side+ty)*side+(tx+side-1)%side,xp=(tz*side+ty)*side+(tx+1)%side;
   int ym=(tz*side+(ty+side-1)%side)*side+tx,yp=(tz*side+(ty+1)%side)*side+tx;
   int zm=(((tz+side-1)%side)*side+ty)*side+tx,zp=(((tz+1)%side)*side+ty)*side+tx;
   next[i]=step(q[i],q[xm],q[xp],q[ym],q[yp],q[zm],q[zp],in[i]);
  }q.swap(next);
 }return q;
}
static std::vector<Grid> run_scalar(const std::vector<Grid>&src,const std::vector<Grid>&in,int side,int it){
 auto q=src;const int width=side*4;const auto&lut=table();
 for(int t=0;t<it;++t){std::vector<Grid>next(q.size());
  for(int tz=0;tz<side;++tz)for(int ty=0;ty<side;++ty)for(int tx=0;tx<side;++tx){int tile=(tz*side+ty)*side+tx;
   for(int z=0;z<4;++z)for(int y=0;y<4;++y)for(int x=0;x<4;++x){int gz=tz*4+z,gy=ty*4+y,gx=tx*4+x,idx=z*16+y*4+x;
    auto at=[&](int zz,int yy,int xx)->uint8_t{zz=(zz+width)%width;yy=(yy+width)%width;xx=(xx+width)%width;int ti=((zz/4)*side+yy/4)*side+xx/4;return q[ti][(zz%4)*16+(yy%4)*4+(xx%4)];};
    uint8_t m=q[tile][idx]^at(gz-1,gy,gx)^at(gz+1,gy,gx)^at(gz,gy-1,gx)^at(gz,gy+1,gx)^at(gz,gy,gx-1)^at(gz,gy,gx+1)^in[tile][idx];
    next[tile][idx]=lut[m];
   }
  }q.swap(next);
 }return q;
}
static double med(std::vector<double>v){std::sort(v.begin(),v.end());return v[v.size()/2];}
template<class F>static double bench(F f,int reps){f();std::vector<double>v;for(int i=0;i<reps;++i){auto a=Clock::now();f();auto b=Clock::now();v.push_back(std::chrono::duration<double,std::milli>(b-a).count());}return med(v);}
int main(int argc,char**argv){
 int side=26,iters=8,reps=7;bool smoke=false;
 for(int i=1;i<argc;++i){std::string x=argv[i];if(x=="--smoke")smoke=true;else if(x=="--tiles"&&i+1<argc)side=std::atoi(argv[++i]);else if(x=="--iterations"&&i+1<argc)iters=std::atoi(argv[++i]);else if(x=="--repeats"&&i+1<argc)reps=std::atoi(argv[++i]);}
 if(smoke){side=3;iters=3;reps=3;}if(side<2||iters<1||reps<1)return 2;
 int count=side*side*side;std::vector<Grid>gs(count),is(count);uint32_t seed=0x4d463331u;
 for(int q=0;q<count;++q)for(int i=0;i<64;++i){seed=seed*1664525u+1013904223u;gs[q][i]=(seed>>24)&15;seed=seed*1664525u+1013904223u;is[q][i]=(seed>>24)&15;}
 std::vector<P4>ps(count),pi(count);for(int q=0;q<count;++q){ps[q]=enc(gs[q]);pi[q]=enc(is[q]);}
 auto ref=run_scalar(gs,is,side,iters);auto got=run_bits(ps,pi,side,iters);
 for(int q=0;q<count;++q)if(dec(got[q])!=ref[q]){std::cerr<<"3D mesh mismatch tile "<<q<<"\n";return 3;}
 double st=bench([&](){volatile auto z=run_scalar(gs,is,side,iters);(void)z;},reps),bt=bench([&](){volatile auto z=run_bits(ps,pi,side,iters);(void)z;},reps);
 std::cout<<std::fixed<<std::setprecision(6)<<"{\"topology\":\"globally_connected_tiled_3d_torus\",\"tiles_per_axis\":"<<side<<",\"tile_size\":4,\"nodes\":"<<count*64<<",\"iterations\":"<<iters<<",\"exact_match\":true,\"scalar_ms\":"<<st<<",\"bitsliced_ms\":"<<bt<<",\"speedup\":"<<st/bt<<",\"state_bytes\":"<<count*32<<",\"byte_reference_state_bytes\":"<<count*64<<"}\n";
}
