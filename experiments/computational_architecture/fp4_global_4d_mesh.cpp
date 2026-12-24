// Pass 13: globally connected 4D torus; 2x2x4x4 nodes per 64-way bit-sliced tile.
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
static constexpr int EXT[4]={2,2,4,4},STR[4]={32,16,4,1};
static constexpr U64 gf_reduce_dummy=0; // Keeps the tile geometry constants visibly separate from field arithmetic.
struct Masks{U64 first[4]{},last[4]{};Masks(){for(int i=0;i<64;++i){int c[4]={i/32,(i/16)%2,(i/4)%4,i%4};for(int a=0;a<4;++a){if(c[a]==0)first[a]|=U64(1)<<i;if(c[a]==EXT[a]-1)last[a]|=U64(1)<<i;}}}};
static inline P4 gf_mul(const P4&a,const P4&b){U64 p[7]={};for(int i=0;i<4;++i)for(int j=0;j<4;++j)p[i+j]^=a[i]&b[j];for(int k=6;k>=4;--k){U64 v=p[k];p[k-4]^=v;p[k-3]^=v;}return {p[0],p[1],p[2],p[3]};}
static inline P4 sbox(const P4&x){P4 x2=gf_mul(x,x),x4=gf_mul(x2,x2),x8=gf_mul(x4,x4),iv=gf_mul(gf_mul(x2,x4),x8);return {~iv[3],iv[0],iv[1],~iv[2]};}
static inline U64 minus_axis(U64 s,U64 prev,U64 first,U64 last,int stride,int extent){(void)first;return ((s&~last)<<stride)|(prev&last)>>( (extent-1)*stride );}
static inline U64 plus_axis(U64 s,U64 next,U64 first,U64 last,int stride,int extent){(void)last;return ((s&~first)>>stride)|((next&first)<<((extent-1)*stride));}
static inline P4 step(const P4&s,const P4&am,const P4&ap,const P4&bm,const P4&bp,const P4&cm,const P4&cp,const P4&dm,const P4&dp,const P4&in,const Masks&m){
 P4 v{};for(int b=0;b<4;++b){U64 a0=minus_axis(s[b],am[b],m.first[0],m.last[0],STR[0],EXT[0]),a1=plus_axis(s[b],ap[b],m.first[0],m.last[0],STR[0],EXT[0]);
 U64 b0=minus_axis(s[b],bm[b],m.first[1],m.last[1],STR[1],EXT[1]),b1=plus_axis(s[b],bp[b],m.first[1],m.last[1],STR[1],EXT[1]);
 U64 c0=minus_axis(s[b],cm[b],m.first[2],m.last[2],STR[2],EXT[2]),c1=plus_axis(s[b],cp[b],m.first[2],m.last[2],STR[2],EXT[2]);
 U64 d0=minus_axis(s[b],dm[b],m.first[3],m.last[3],STR[3],EXT[3]),d1=plus_axis(s[b],dp[b],m.first[3],m.last[3],STR[3],EXT[3]);
 v[b]=s[b]^a0^a1^b0^b1^c0^c1^d0^d1^in[b];}return sbox(v);
}
static inline uint8_t gf(uint8_t a,uint8_t b){uint8_t o=0;for(int i=0;i<4;++i){if(b&1)o^=a;b>>=1;a<<=1;if(a&16)a^=0x13;}return o&15;}
static inline uint8_t sb(uint8_t x){uint8_t iv=0;if(x)for(uint8_t y=1;y<16;++y)if(gf(x,y)==1){iv=y;break;}return static_cast<uint8_t>((((iv<<1)|(iv>>3))^9)&15);}
static const std::array<uint8_t,16>& table(){static std::array<uint8_t,16>t{};static bool ok=false;if(!ok){for(int i=0;i<16;++i)t[i]=sb(i);ok=true;}return t;}
static inline P4 enc(const Grid&g){P4 p{};for(int i=0;i<64;++i)for(int b=0;b<4;++b)if(g[i]&(1<<b))p[b]|=U64(1)<<i;return p;}
static inline Grid dec(const P4&p){Grid g{};for(int i=0;i<64;++i)for(int b=0;b<4;++b)g[i]|=static_cast<uint8_t>(((p[b]>>i)&1)<<b);return g;}
static inline int tile_index(int a,int b,int c,int d,int side){return (((a*side+b)*side+c)*side+d);}
static std::vector<P4> run_bits(const std::vector<P4>&src,const std::vector<P4>&in,int side,int it,const Masks&m){
 auto q=src;for(int t=0;t<it;++t){std::vector<P4>next(q.size());
 for(int a=0;a<side;++a)for(int b=0;b<side;++b)for(int c=0;c<side;++c)for(int d=0;d<side;++d){int i=tile_index(a,b,c,d,side);
 int am=tile_index((a+side-1)%side,b,c,d,side),ap=tile_index((a+1)%side,b,c,d,side),bm=tile_index(a,(b+side-1)%side,c,d,side),bp=tile_index(a,(b+1)%side,c,d,side);
 int cm=tile_index(a,b,(c+side-1)%side,d,side),cp=tile_index(a,b,(c+1)%side,d,side),dm=tile_index(a,b,c,(d+side-1)%side,side),dp=tile_index(a,b,c,(d+1)%side,side);
 next[i]=step(q[i],q[am],q[ap],q[bm],q[bp],q[cm],q[cp],q[dm],q[dp],in[i],m);
 }q.swap(next);}return q;
}
static std::vector<Grid> run_scalar(const std::vector<Grid>&src,const std::vector<Grid>&in,int side,int it){
 auto q=src;const int dims[4]={2*side,2*side,4*side,4*side};const auto&lut=table();
 for(int t=0;t<it;++t){std::vector<Grid>next(q.size());
 for(int ta=0;ta<side;++ta)for(int tb=0;tb<side;++tb)for(int tc=0;tc<side;++tc)for(int td=0;td<side;++td){int tile=tile_index(ta,tb,tc,td,side);
 for(int a=0;a<2;++a)for(int b=0;b<2;++b)for(int c=0;c<4;++c)for(int d=0;d<4;++d){int ga=ta*2+a,gb=tb*2+b,gc=tc*4+c,gd=td*4+d,idx=a*32+b*16+c*4+d;
 auto at=[&](int aa,int bb,int cc,int dd)->uint8_t{aa=(aa+dims[0])%dims[0];bb=(bb+dims[1])%dims[1];cc=(cc+dims[2])%dims[2];dd=(dd+dims[3])%dims[3];int ti=tile_index(aa/2,bb/2,cc/4,dd/4,side),li=(aa%2)*32+(bb%2)*16+(cc%4)*4+(dd%4);return q[ti][li];};
 uint8_t m=q[tile][idx]^at(ga-1,gb,gc,gd)^at(ga+1,gb,gc,gd)^at(ga,gb-1,gc,gd)^at(ga,gb+1,gc,gd)^at(ga,gb,gc-1,gd)^at(ga,gb,gc+1,gd)^at(ga,gb,gc,gd-1)^at(ga,gb,gc,gd+1)^in[tile][idx];
 next[tile][idx]=lut[m];
 }}q.swap(next);}return q;
}
static double med(std::vector<double>v){std::sort(v.begin(),v.end());return v[v.size()/2];}
template<class F>static double bench(F f,int reps){f();std::vector<double>v;for(int i=0;i<reps;++i){auto a=Clock::now();f();auto b=Clock::now();v.push_back(std::chrono::duration<double,std::milli>(b-a).count());}return med(v);}
int main(int argc,char**argv){
 int side=12,iters=8,reps=7;bool smoke=false;
 for(int i=1;i<argc;++i){std::string x=argv[i];if(x=="--smoke")smoke=true;else if(x=="--tiles"&&i+1<argc)side=std::atoi(argv[++i]);else if(x=="--iterations"&&i+1<argc)iters=std::atoi(argv[++i]);else if(x=="--repeats"&&i+1<argc)reps=std::atoi(argv[++i]);}
 if(smoke){side=2;iters=2;reps=3;}if(side<2||iters<1||reps<1)return 2;
 int count=side*side*side*side;std::vector<Grid>gs(count),is(count);uint32_t seed=0x4d463431u;
 for(int q=0;q<count;++q)for(int i=0;i<64;++i){seed=seed*1664525u+1013904223u;gs[q][i]=(seed>>24)&15;seed=seed*1664525u+1013904223u;is[q][i]=(seed>>24)&15;}
 std::vector<P4>ps(count),pi(count);for(int q=0;q<count;++q){ps[q]=enc(gs[q]);pi[q]=enc(is[q]);}Masks masks;
 auto ref=run_scalar(gs,is,side,iters);auto got=run_bits(ps,pi,side,iters,masks);
 for(int q=0;q<count;++q)if(dec(got[q])!=ref[q]){std::cerr<<"4D mesh mismatch tile "<<q<<"\n";return 3;}
 double st=bench([&](){volatile auto z=run_scalar(gs,is,side,iters);(void)z;},reps),bt=bench([&](){volatile auto z=run_bits(ps,pi,side,iters,masks);(void)z;},reps);
 std::cout<<std::fixed<<std::setprecision(6)<<"{\"topology\":\"globally_connected_tiled_4d_torus\",\"tiles_per_axis\":"<<side<<",\"tile_shape\":\"2x2x4x4\",\"nodes\":"<<count*64<<",\"iterations\":"<<iters<<",\"exact_match\":true,\"scalar_ms\":"<<st<<",\"bitsliced_ms\":"<<bt<<",\"speedup\":"<<st/bt<<",\"state_bytes\":"<<count*32<<",\"byte_reference_state_bytes\":"<<count*64<<"}\n";
}
