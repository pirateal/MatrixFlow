// Pass 21: compact 16-bit neighbour schedule with amortization accounting.
#define main pass14_kernel_benchmark_main
#include "fp4_weighted_4d_mesh.cpp"
#undef main
#include <limits>
static uint64_t sink21=0;
struct Entry21 { std::array<uint16_t,8> nbr{}; std::array<uint8_t,8> weight{}; };
static_assert(sizeof(Entry21)==24,"Pass21 schedule must be 24 bytes/tile");
struct Schedule21 {
 int side,n; std::vector<Entry21> e;
 explicit Schedule21(int s):side(s),n(s*s*s*s),e(n) {
  if(n>65536)throw std::runtime_error("16-bit tile index capacity exceeded");
  for(int a=0;a<s;++a)for(int b=0;b<s;++b)for(int c=0;c<s;++c)for(int d=0;d<s;++d){
   int i=tile_index(a,b,c,d,s);
   int nb[8]={
    tile_index((a+s-1)%s,b,c,d,s),tile_index((a+1)%s,b,c,d,s),
    tile_index(a,(b+s-1)%s,c,d,s),tile_index(a,(b+1)%s,c,d,s),
    tile_index(a,b,(c+s-1)%s,d,s),tile_index(a,b,(c+1)%s,d,s),
    tile_index(a,b,c,(d+s-1)%s,s),tile_index(a,b,c,(d+1)%s,s)};
   for(int dir=0;dir<8;++dir){e[i].nbr[dir]=static_cast<uint16_t>(nb[dir]);e[i].weight[dir]=static_cast<uint8_t>(coefficient(a,b,c,d,dir));}
  }
 }
};
static std::vector<P4> run_scheduled21(const std::vector<P4>&src,const std::vector<P4>&in,const Schedule21&S,const Masks&m,int it){
 std::vector<P4> q=src,next(src.size());
 for(int t=0;t<it;++t){
  for(int i=0;i<S.n;++i){
   P4 v=pxor(q[i],in[i]);
   for(int dir=0;dir<8;++dir){
    int axis=dir/2,extent=EXT[axis],stride=STR[axis];
    const P4& neighbour=q[S.e[i].nbr[dir]];P4 term{};
    for(int bit=0;bit<4;++bit)
     term[bit]=dir%2?plus_axis(q[i][bit],neighbour[bit],m.first[axis],stride,extent)
                    :minus_axis(q[i][bit],neighbour[bit],m.last[axis],stride,extent);
    v=pxor(v,mul_const(term,S.e[i].weight[dir]));
   }
   next[i]=sbox(v);
  }
  q.swap(next);
 }
 return q;
}
static uint64_t checksum21(const std::vector<P4>&v){uint64_t s=0x9e3779b97f4a7c15ULL;for(const auto&p:v)for(auto x:p)s=(s^x)*0x100000001b3ULL;return s;}
static double med21(std::vector<double>v){std::sort(v.begin(),v.end());return v[v.size()/2];}
#ifndef MATRIXFLOW_PASS21_LIBRARY_ONLY
int main(int argc,char**argv){
 int side=12,iters=8,reps=9;bool smoke=false;
 for(int i=1;i<argc;++i){std::string x=argv[i];if(x=="--smoke")smoke=true;else if(x=="--tiles"&&i+1<argc)side=std::atoi(argv[++i]);else if(x=="--iterations"&&i+1<argc)iters=std::atoi(argv[++i]);else if(x=="--repeats"&&i+1<argc)reps=std::atoi(argv[++i]);}
 if(smoke){side=2;iters=2;reps=3;}if(side<2||iters<1||reps<3)return 2;
 int n=side*side*side*side;if(n>65536){std::cerr<<"tile count exceeds uint16 schedule capacity\n";return 2;}
 std::vector<P4>state(n),input(n);uint32_t seed=0x4d463432u;
 for(int i=0;i<n;++i){Grid g{},x{};for(int k=0;k<64;++k){seed=seed*1664525u+1013904223u;g[k]=(seed>>24)&15;seed=seed*1664525u+1013904223u;x[k]=(seed>>24)&15;}state[i]=enc(g);input[i]=enc(x);}
 Masks masks;init_mul();
 auto build0=Clock::now();Schedule21 schedule(side);auto build1=Clock::now();
 auto reference=run_bits(state,input,side,iters,masks);
 auto actual=run_scheduled21(state,input,schedule,masks,iters);
 for(int i=0;i<n;++i)if(dec(actual[i])!=dec(reference[i])){std::cerr<<"compact schedule mismatch at tile "<<i<<"\n";return 3;}
 auto bench=[&](bool scheduled){std::vector<double>v;uint64_t c=0;for(int r=0;r<reps;++r){auto a=Clock::now();auto out=scheduled?run_scheduled21(state,input,schedule,masks,iters):run_bits(state,input,side,iters,masks);c+=checksum21(out);auto b=Clock::now();v.push_back(std::chrono::duration<double,std::milli>(b-a).count());}sink21+=c;return med21(v);};
 double row=bench(false),pre=bench(true);
 double build=std::chrono::duration<double,std::milli>(build1-build0).count();
 double saving=row-pre;double break_even=saving>0?build/saving:-1.0;
 std::cout<<std::fixed<<std::setprecision(6)<<"{\"experiment\":\"pass21_compact_16bit_4d_schedule\",\"tiles_per_axis\":"<<side<<",\"tiles\":"<<n<<",\"nodes\":"<<n*64<<",\"iterations\":"<<iters<<",\"repeats\":"<<reps<<",\"exact_match\":true,\"row_major_ms\":"<<row<<",\"compact_scheduled_ms\":"<<pre<<",\"row_over_scheduled\":"<<row/pre<<",\"schedule_build_ms\":"<<build<<",\"schedule_bytes\":"<<n*sizeof(Entry21)<<",\"state_bytes\":"<<n*32<<",\"break_even_reuses\":"<<break_even<<",\"checksum\":"<<sink21<<"}\n";
}

#endif // MATRIXFLOW_PASS21_LIBRARY_ONLY
