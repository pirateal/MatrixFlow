// Pass 20: precomputed 4D neighbour/weight schedule for bit-sliced FP4.
#define main pass14_kernel_benchmark_main
#include "fp4_weighted_4d_mesh.cpp"
#undef main
static uint64_t sink20=0;
struct Entry20 { std::array<int,8> nbr{}; std::array<uint8_t,8> weight{}; };
struct Schedule20 {
 int side,n; std::vector<Entry20> e;
 explicit Schedule20(int s):side(s),n(s*s*s*s),e(n) {
  for(int a=0;a<s;++a)for(int b=0;b<s;++b)for(int c=0;c<s;++c)for(int d=0;d<s;++d){
   int i=tile_index(a,b,c,d,s);
   int nb[8]={
    tile_index((a+s-1)%s,b,c,d,s),tile_index((a+1)%s,b,c,d,s),
    tile_index(a,(b+s-1)%s,c,d,s),tile_index(a,(b+1)%s,c,d,s),
    tile_index(a,b,(c+s-1)%s,d,s),tile_index(a,b,(c+1)%s,d,s),
    tile_index(a,b,c,(d+s-1)%s,s),tile_index(a,b,c,(d+1)%s,s)};
   for(int dir=0;dir<8;++dir){e[i].nbr[dir]=nb[dir];e[i].weight[dir]=static_cast<uint8_t>(coefficient(a,b,c,d,dir));}
  }
 }
};
static std::vector<P4> run_scheduled20(const std::vector<P4>&src,const std::vector<P4>&in,const Schedule20&S,const Masks&m,int it){
 std::vector<P4> q=src,next(src.size());
 for(int t=0;t<it;++t){
  for(int i=0;i<S.n;++i){
   P4 v=pxor(q[i],in[i]);
   for(int dir=0;dir<8;++dir){
    int axis=dir/2,extent=EXT[axis],stride=STR[axis];
    const P4& neighbour=q[S.e[i].nbr[dir]]; P4 term{};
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
static uint64_t checksum20(const std::vector<P4>&v){uint64_t s=0;for(const auto&p:v)for(auto x:p)s=(s*1315423911u)^x;return s;}
static double median20(std::vector<double>v){std::sort(v.begin(),v.end());return v[v.size()/2];}
int main(int argc,char**argv){
 int side=12,iters=8,reps=9;bool smoke=false;
 for(int i=1;i<argc;++i){std::string x=argv[i];if(x=="--smoke")smoke=true;else if(x=="--tiles"&&i+1<argc)side=std::atoi(argv[++i]);else if(x=="--iterations"&&i+1<argc)iters=std::atoi(argv[++i]);else if(x=="--repeats"&&i+1<argc)reps=std::atoi(argv[++i]);}
 if(smoke){side=2;iters=2;reps=3;}if(side<2||iters<1||reps<3)return 2;
 int n=side*side*side*side;std::vector<P4>state(n),input(n);uint32_t seed=0x4d463432u;
 for(int i=0;i<n;++i){Grid g{},x{};for(int k=0;k<64;++k){seed=seed*1664525u+1013904223u;g[k]=(seed>>24)&15;seed=seed*1664525u+1013904223u;x[k]=(seed>>24)&15;}state[i]=enc(g);input[i]=enc(x);}
 Masks masks;init_mul();Schedule20 schedule(side);
 auto reference=run_bits(state,input,side,iters,masks);
 auto actual=run_scheduled20(state,input,schedule,masks,iters);
 for(int i=0;i<n;++i)if(dec(actual[i])!=dec(reference[i])){std::cerr<<"scheduled exactness mismatch at tile "<<i<<"\n";return 3;}
 auto bench=[&](bool scheduled){std::vector<double>v;for(int r=0;r<reps;++r){auto a=Clock::now();auto out=scheduled?run_scheduled20(state,input,schedule,masks,iters):run_bits(state,input,side,iters,masks);sink20^=checksum20(out);auto b=Clock::now();v.push_back(std::chrono::duration<double,std::milli>(b-a).count());}return median20(v);};
 double row=bench(false),pre=bench(true);
 std::cout<<std::fixed<<std::setprecision(6)<<"{\"experiment\":\"pass20_precomputed_4d_schedule\",\"tiles_per_axis\":"<<side<<",\"nodes\":"<<n*64<<",\"iterations\":"<<iters<<",\"repeats\":"<<reps<<",\"exact_match\":true,\"row_major_ms\":"<<row<<",\"scheduled_ms\":"<<pre<<",\"row_over_scheduled\":"<<row/pre<<",\"schedule_bytes\":"<<n*sizeof(Entry20)<<",\"checksum\":"<<sink20<<"}\n";
}
