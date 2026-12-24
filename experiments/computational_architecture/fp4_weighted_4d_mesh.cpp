// Pass 14: 4D lattice with heterogeneous, per-tile GF(16) directional coupling weights.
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
struct Masks{U64 first[4]{},last[4]{};Masks(){for(int i=0;i<64;++i){int c[4]={i/32,(i/16)%2,(i/4)%4,i%4};for(int a=0;a<4;++a){if(c[a]==0)first[a]|=U64(1)<<i;if(c[a]==EXT[a]-1)last[a]|=U64(1)<<i;}}}};
static inline P4 gf_mul(const P4&a,const P4&b){U64 p[7]={};for(int i=0;i<4;++i)for(int j=0;j<4;++j)p[i+j]^=a[i]&b[j];for(int k=6;k>=4;--k){U64 v=p[k];p[k-4]^=v;p[k-3]^=v;}return {p[0],p[1],p[2],p[3]};}
static inline P4 sbox(const P4&x){P4 x2=gf_mul(x,x),x4=gf_mul(x2,x2),x8=gf_mul(x4,x4),iv=gf_mul(gf_mul(x2,x4),x8);return {~iv[3],iv[0],iv[1],~iv[2]};}
static inline P4 pxor(P4 a,const P4&b){for(int i=0;i<4;++i)a[i]^=b[i];return a;}
static inline P4 xtime(P4 a){return {a[3],a[0]^a[3],a[1],a[2]};}
static inline P4 mul_const(P4 a,int c){P4 out{};for(int i=0;i<4;++i){if(c&(1<<i))out=pxor(out,a);a=xtime(a);}return out;}
static inline uint8_t gf_scalar(uint8_t a,uint8_t b){uint8_t out=0;for(int i=0;i<4;++i){if(b&1)out^=a;b>>=1;a<<=1;if(a&16)a^=0x13;}return out&15;}
static uint8_t MUL[16][16]{};static void init_mul(){for(int a=0;a<16;++a)for(int b=0;b<16;++b)MUL[a][b]=gf_scalar(static_cast<uint8_t>(a),static_cast<uint8_t>(b));}
static inline uint8_t sb(uint8_t x){uint8_t iv=0;if(x)for(uint8_t y=1;y<16;++y)if(gf_scalar(x,y)==1){iv=y;break;}return static_cast<uint8_t>((((iv<<1)|(iv>>3))^9)&15);}
static const std::array<uint8_t,16>& table(){static std::array<uint8_t,16>t{};static bool ok=false;if(!ok){for(int i=0;i<16;++i)t[i]=sb(i);ok=true;}return t;}
static inline int tile_index(int a,int b,int c,int d,int side){return (((a*side+b)*side+c)*side+d);}
static inline int coefficient(int a,int b,int c,int d,int dir){return 1+((a*3+b*5+c*7+d*11+dir*2)%15);}
// Pass47: the coefficient depends on the global tile coordinate, but only through
// one of 15 residues. Precompute those 15 residues across all eight directions (120 B).
using CoeffTable47 = std::array<std::array<uint8_t,8>,15>;
static constexpr CoeffTable47 make_coeff_table47() {
 CoeffTable47 table{};
 for(int residue=0;residue<15;++residue)
  for(int dir=0;dir<8;++dir)
   table[residue][dir]=static_cast<uint8_t>(1+((residue+dir*2)%15));
 return table;
}
static constexpr CoeffTable47 COEFF_TABLE47=make_coeff_table47();

static inline P4 enc(const Grid&g){P4 p{};for(int i=0;i<64;++i)for(int b=0;b<4;++b)if(g[i]&(1<<b))p[b]|=U64(1)<<i;return p;}
static inline Grid dec(const P4&p){Grid g{};for(int i=0;i<64;++i)for(int b=0;b<4;++b)g[i]|=static_cast<uint8_t>(((p[b]>>i)&1)<<b);return g;}
static inline U64 minus_axis(U64 s,U64 prev,U64 last,int stride,int extent){return ((s&~last)<<stride)|((prev&last)>>((extent-1)*stride));}
static inline U64 plus_axis(U64 s,U64 next,U64 first,int stride,int extent){return ((s&~first)>>stride)|((next&first)<<((extent-1)*stride));}
static std::vector<P4> run_bits(const std::vector<P4>&src,const std::vector<P4>&in,int side,int it,const Masks&m){
 auto q=src;for(int t=0;t<it;++t){std::vector<P4>next(q.size());
 for(int a=0;a<side;++a)for(int b=0;b<side;++b)for(int c=0;c<side;++c)for(int d=0;d<side;++d){int i=tile_index(a,b,c,d,side);
 int nb[8]={tile_index((a+side-1)%side,b,c,d,side),tile_index((a+1)%side,b,c,d,side),tile_index(a,(b+side-1)%side,c,d,side),tile_index(a,(b+1)%side,c,d,side),tile_index(a,b,(c+side-1)%side,d,side),tile_index(a,b,(c+1)%side,d,side),tile_index(a,b,c,(d+side-1)%side,side),tile_index(a,b,c,(d+1)%side,side)};
 P4 v=pxor(q[i],in[i]);for(int dir=0;dir<8;++dir){int axis=dir/2,extent=EXT[axis],stride=STR[axis];P4 term{};
  for(int bit=0;bit<4;++bit){U64 shifted=dir%2?plus_axis(q[i][bit],q[nb[dir]][bit],m.first[axis],stride,extent):minus_axis(q[i][bit],q[nb[dir]][bit],m.last[axis],stride,extent);term[bit]=shifted;}
  int wt=coefficient(a,b,c,d,dir);v=pxor(v,mul_const(term,wt));
 }
 next[i]=sbox(v);
 }q.swap(next);}return q;
}
// Pass41 candidate: two reusable state buffers and direct periodic neighbour strides.
// The original run_bits above remains unchanged as a differential reference.
static std::vector<P4> run_bits_optimized(const std::vector<P4>& src,
                                          const std::vector<P4>& in,
                                          int side, int iterations,
                                          const Masks& masks) {
 auto current=src;
 std::vector<P4> next(src.size());
 const int stride_a=side*side*side,stride_b=side*side,stride_c=side;
 const int wrap_a=(side-1)*stride_a,wrap_b=(side-1)*stride_b;
 const int wrap_c=(side-1)*stride_c,wrap_d=side-1;
 for(int step=0;step<iterations;++step){
  int tile=0;
  for(int a=0;a<side;++a)for(int b=0;b<side;++b)for(int c=0;c<side;++c)for(int d=0;d<side;++d,++tile){
   const int nb[8]={
    tile+(a==0?wrap_a:-stride_a),tile+(a+1==side?-wrap_a:stride_a),
    tile+(b==0?wrap_b:-stride_b),tile+(b+1==side?-wrap_b:stride_b),
    tile+(c==0?wrap_c:-stride_c),tile+(c+1==side?-wrap_c:stride_c),
    tile+(d==0?wrap_d:-1),tile+(d+1==side?-wrap_d:1)
   };
   P4 value=pxor(current[tile],in[tile]);
   for(int dir=0;dir<8;++dir){
    const int axis=dir/2,extent=EXT[axis],stride=STR[axis];
    P4 term{};
    for(int bit=0;bit<4;++bit){
     const U64 shifted=(dir&1)
      ?plus_axis(current[tile][bit],current[nb[dir]][bit],masks.first[axis],stride,extent)
      :minus_axis(current[tile][bit],current[nb[dir]][bit],masks.last[axis],stride,extent);
     term[bit]=shifted;
    }
    value=pxor(value,mul_const(term,coefficient(a,b,c,d,dir)));
   }
   next[tile]=sbox(value);
  }
  current.swap(next);
 }
 return current;
}
// Pass44: exact direct Boolean network for the existing 4-bit GF(16) S-box.
// This is algebraically identical to sbox(), but avoids the inverse/multiply chain.
static inline P4 sbox_anf(const P4& x) {
 const U64 x01=x[0]&x[1],x02=x[0]&x[2],x12=x[1]&x[2];
 const U64 x03=x[0]&x[3],x13=x[1]&x[3],x23=x[2]&x[3];
 const U64 x012=x01&x[2],x013=x01&x[3],x023=x02&x[3],x123=x12&x[3];
 const U64 one=~U64(0);
 return {
  one^x[1]^x[2]^x[3]^x03^x13^x23^x123,
  x[0]^x[1]^x[2]^x02^x12^x012^x[3]^x123,
  x01^x02^x12^x[3]^x13^x013,
  one^x01^x[2]^x02^x[3]^x03^x023
 };
}

// Pass44 formula-driven ANF kernel retained as a differential reference.
// The preferred callable run_bits_optimized_anf() is defined below and uses Pass47's residue table.
static std::vector<P4> run_bits_optimized_anf_formula(const std::vector<P4>& src,
                                              const std::vector<P4>& in,
                                              int side, int iterations,
                                              const Masks& masks) {
 auto current=src;
 std::vector<P4> next(src.size());
 const int stride_a=side*side*side,stride_b=side*side,stride_c=side;
 const int wrap_a=(side-1)*stride_a,wrap_b=(side-1)*stride_b;
 const int wrap_c=(side-1)*stride_c,wrap_d=side-1;
 for(int step=0;step<iterations;++step){
  int tile=0;
  for(int a=0;a<side;++a)for(int b=0;b<side;++b)for(int c=0;c<side;++c)for(int d=0;d<side;++d,++tile){
   const int nb[8]={
    tile+(a==0?wrap_a:-stride_a),tile+(a+1==side?-wrap_a:stride_a),
    tile+(b==0?wrap_b:-stride_b),tile+(b+1==side?-wrap_b:stride_b),
    tile+(c==0?wrap_c:-stride_c),tile+(c+1==side?-wrap_c:stride_c),
    tile+(d==0?wrap_d:-1),tile+(d+1==side?-wrap_d:1)
   };
   P4 value=pxor(current[tile],in[tile]);
   for(int dir=0;dir<8;++dir){
    const int axis=dir/2,extent=EXT[axis],stride=STR[axis];
    P4 term{};
    for(int bit=0;bit<4;++bit){
     const U64 shifted=(dir&1)
      ?plus_axis(current[tile][bit],current[nb[dir]][bit],masks.first[axis],stride,extent)
      :minus_axis(current[tile][bit],current[nb[dir]][bit],masks.last[axis],stride,extent);
     term[bit]=shifted;
    }
    value=pxor(value,mul_const(term,coefficient(a,b,c,d,dir)));
   }
   next[tile]=sbox_anf(value);
  }
  current.swap(next);
 }
 return current;
}
// Pass46: shared-subexpression ANF S-box with fewer XOR operations.
// Pass44's 10 non-linear monomials are retained; five XOR intermediates are shared.
static inline P4 sbox_anf_shared(const P4& x) {
 const U64 x01=x[0]&x[1],x02=x[0]&x[2],x12=x[1]&x[2];
 const U64 x03=x[0]&x[3],x13=x[1]&x[3],x23=x[2]&x[3];
 const U64 x012=x01&x[2],x013=x01&x[3],x023=x02&x[3],x123=x12&x[3];
 const U64 z0=x[2]^x[3];
 const U64 z1=(~U64(0))^x03;
 const U64 z2=x[1]^x123;
 const U64 z3=z0^z1;
 const U64 z4=x02^x12;
 return {
  x13^x23^z2^z3,
  x[0]^x012^z0^z2^z4,
  x01^x013^x13^x[3]^z4,
  x01^x02^x023^z3
 };
}

static std::vector<P4> run_bits_optimized_anf_shared(const std::vector<P4>& src,
                                                     const std::vector<P4>& in,
                                                     int side, int iterations,
                                                     const Masks& masks) {
 auto current=src;
 std::vector<P4> next(src.size());
 const int stride_a=side*side*side,stride_b=side*side,stride_c=side;
 const int wrap_a=(side-1)*stride_a,wrap_b=(side-1)*stride_b;
 const int wrap_c=(side-1)*stride_c,wrap_d=side-1;
 for(int step=0;step<iterations;++step){
  int tile=0;
  for(int a=0;a<side;++a)for(int b=0;b<side;++b)for(int c=0;c<side;++c)for(int d=0;d<side;++d,++tile){
   const int residue=(a*3+b*5+c*7+d*11)%15;
   const int nb[8]={
    tile+(a==0?wrap_a:-stride_a),tile+(a+1==side?-wrap_a:stride_a),
    tile+(b==0?wrap_b:-stride_b),tile+(b+1==side?-wrap_b:stride_b),
    tile+(c==0?wrap_c:-stride_c),tile+(c+1==side?-wrap_c:stride_c),
    tile+(d==0?wrap_d:-1),tile+(d+1==side?-wrap_d:1)
   };
   P4 value=pxor(current[tile],in[tile]);
   for(int dir=0;dir<8;++dir){
    const int axis=dir/2,extent=EXT[axis],stride=STR[axis];
    P4 term{};
    for(int bit=0;bit<4;++bit){
     const U64 shifted=(dir&1)
      ?plus_axis(current[tile][bit],current[nb[dir]][bit],masks.first[axis],stride,extent)
      :minus_axis(current[tile][bit],current[nb[dir]][bit],masks.last[axis],stride,extent);
     term[bit]=shifted;
    }
    value=pxor(value,mul_const(term,COEFF_TABLE47[residue][dir]));
   }
   next[tile]=sbox_anf_shared(value);
  }
  current.swap(next);
 }
 return current;
}
static std::vector<P4> run_bits_optimized_anf_coeff_table(
 const std::vector<P4>& src,const std::vector<P4>& in,int side,int iterations,
 const Masks& masks) {
 auto current=src;
 std::vector<P4> next(src.size());
 const int stride_a=side*side*side,stride_b=side*side,stride_c=side;
 const int wrap_a=(side-1)*stride_a,wrap_b=(side-1)*stride_b;
 const int wrap_c=(side-1)*stride_c,wrap_d=side-1;
 for(int step=0;step<iterations;++step){
  int tile=0;
  for(int a=0;a<side;++a)for(int b=0;b<side;++b)for(int c=0;c<side;++c)for(int d=0;d<side;++d,++tile){
   const int residue=(a*3+b*5+c*7+d*11)%15;
   const int nb[8]={
    tile+(a==0?wrap_a:-stride_a),tile+(a+1==side?-wrap_a:stride_a),
    tile+(b==0?wrap_b:-stride_b),tile+(b+1==side?-wrap_b:stride_b),
    tile+(c==0?wrap_c:-stride_c),tile+(c+1==side?-wrap_c:stride_c),
    tile+(d==0?wrap_d:-1),tile+(d+1==side?-wrap_d:1)
   };
   P4 value=pxor(current[tile],in[tile]);
   for(int dir=0;dir<8;++dir){
    const int axis=dir/2,extent=EXT[axis],stride=STR[axis];
    P4 term{};
    for(int bit=0;bit<4;++bit){
     const U64 shifted=(dir&1)
      ?plus_axis(current[tile][bit],current[nb[dir]][bit],masks.first[axis],stride,extent)
      :minus_axis(current[tile][bit],current[nb[dir]][bit],masks.last[axis],stride,extent);
     term[bit]=shifted;
    }
    value=pxor(value,mul_const(term,COEFF_TABLE47[residue][dir]));
   }
   next[tile]=sbox_anf(value);
  }
  current.swap(next);
 }
 return current;
}

// Preferred weighted 4D ANF execution path: Pass47's exact 120-byte residue table.
// The formula-driven implementation remains available as run_bits_optimized_anf_formula().
static std::vector<P4> run_bits_optimized_anf(const std::vector<P4>& src,
                                              const std::vector<P4>& in,
                                              int side, int iterations,
                                              const Masks& masks) {
 return run_bits_optimized_anf_coeff_table(src,in,side,iterations,masks);
}

static std::vector<Grid> run_scalar(const std::vector<Grid>&src,const std::vector<Grid>&in,int side,int it){
 auto q=src;const int dims[4]={2*side,2*side,4*side,4*side};const auto&lut=table();
 for(int t=0;t<it;++t){std::vector<Grid>next(q.size());
 for(int ta=0;ta<side;++ta)for(int tb=0;tb<side;++tb)for(int tc=0;tc<side;++tc)for(int td=0;td<side;++td){int tile=tile_index(ta,tb,tc,td,side);
 for(int a=0;a<2;++a)for(int b=0;b<2;++b)for(int c=0;c<4;++c)for(int d=0;d<4;++d){int ga=ta*2+a,gb=tb*2+b,gc=tc*4+c,gd=td*4+d,idx=a*32+b*16+c*4+d;
 auto at=[&](int aa,int bb,int cc,int dd)->uint8_t{aa=(aa+dims[0])%dims[0];bb=(bb+dims[1])%dims[1];cc=(cc+dims[2])%dims[2];dd=(dd+dims[3])%dims[3];int ti=tile_index(aa/2,bb/2,cc/4,dd/4,side),li=(aa%2)*32+(bb%2)*16+(cc%4)*4+(dd%4);return q[ti][li];};
 int co[8][4]={{ga-1,gb,gc,gd},{ga+1,gb,gc,gd},{ga,gb-1,gc,gd},{ga,gb+1,gc,gd},{ga,gb,gc-1,gd},{ga,gb,gc+1,gd},{ga,gb,gc,gd-1},{ga,gb,gc,gd+1}};
 uint8_t v=q[tile][idx]^in[tile][idx];for(int dir=0;dir<8;++dir)v^=MUL[coefficient(ta,tb,tc,td,dir)][at(co[dir][0],co[dir][1],co[dir][2],co[dir][3])];
 next[tile][idx]=lut[v];
 }}q.swap(next);}return q;
}
static double med(std::vector<double>v){std::sort(v.begin(),v.end());return v[v.size()/2];}
template<class F>static double bench(F f,int reps){f();std::vector<double>v;for(int i=0;i<reps;++i){auto a=Clock::now();f();auto b=Clock::now();v.push_back(std::chrono::duration<double,std::milli>(b-a).count());}return med(v);}
int main(int argc,char**argv){
 int side=12,iters=8,reps=7;bool smoke=false;for(int i=1;i<argc;++i){std::string x=argv[i];if(x=="--smoke")smoke=true;else if(x=="--tiles"&&i+1<argc)side=std::atoi(argv[++i]);else if(x=="--iterations"&&i+1<argc)iters=std::atoi(argv[++i]);else if(x=="--repeats"&&i+1<argc)reps=std::atoi(argv[++i]);}
 if(smoke){side=2;iters=2;reps=3;}if(side<2||iters<1||reps<1)return 2;
 int count=side*side*side*side;std::vector<Grid>gs(count),is(count);uint32_t seed=0x4d463432u;
 for(int q=0;q<count;++q)for(int i=0;i<64;++i){seed=seed*1664525u+1013904223u;gs[q][i]=(seed>>24)&15;seed=seed*1664525u+1013904223u;is[q][i]=(seed>>24)&15;}
 std::vector<P4>ps(count),pi(count);for(int q=0;q<count;++q){ps[q]=enc(gs[q]);pi[q]=enc(is[q]);}Masks masks;init_mul();
 auto ref=run_scalar(gs,is,side,iters);auto got=run_bits(ps,pi,side,iters,masks);
 for(int q=0;q<count;++q)if(dec(got[q])!=ref[q]){std::cerr<<"weighted 4D mismatch tile "<<q<<"\n";return 3;}
 double st=bench([&](){volatile auto z=run_scalar(gs,is,side,iters);(void)z;},reps),bt=bench([&](){volatile auto z=run_bits(ps,pi,side,iters,masks);(void)z;},reps);
 std::cout<<std::fixed<<std::setprecision(6)<<"{\"topology\":\"weighted_heterogeneous_4d_torus\",\"tiles_per_axis\":"<<side<<",\"tile_shape\":\"2x2x4x4\",\"nodes\":"<<count*64<<",\"iterations\":"<<iters<<",\"exact_match\":true,\"scalar_ms\":"<<st<<",\"bitsliced_ms\":"<<bt<<",\"speedup\":"<<st/bt<<",\"state_bytes\":"<<count*32<<",\"byte_reference_state_bytes\":"<<count*64<<"}\n";
}
