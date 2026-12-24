// Pass 19: compare row-major tile traversal with pre-indexed 4D Morton order.
#define main pass14_kernel_benchmark_main
#include "fp4_weighted_4d_mesh.cpp"
#undef main
static uint64_t sink19=0;
static uint64_t checksum19(const std::vector<P4>&v){uint64_t s=0;for(const auto&p:v)for(auto x:p)s=(s*1315423911u)^x;return s;}
struct Layout19{
 int side,n;std::vector<std::array<int,4>>coord;std::vector<std::array<int,8>>nbr;std::vector<int>row_to_morton,order;
 explicit Layout19(int s):side(s),n(s*s*s*s),coord(n),nbr(n),row_to_morton(n){
  std::vector<std::pair<uint64_t,int>>keys;keys.reserve(n);
  for(int a=0;a<s;++a)for(int b=0;b<s;++b)for(int c=0;c<s;++c)for(int d=0;d<s;++d){
   int row=tile_index(a,b,c,d,s);coord[row]={a,b,c,d};uint64_t code=0;
   for(int bit=0;bit<16;++bit){code|=uint64_t((a>>bit)&1)<<(4*bit);code|=uint64_t((b>>bit)&1)<<(4*bit+1);code|=uint64_t((c>>bit)&1)<<(4*bit+2);code|=uint64_t((d>>bit)&1)<<(4*bit+3);}
   keys.push_back({code,row});
  }
  std::sort(keys.begin(),keys.end());order.resize(n);
  for(int m=0;m<n;++m){order[m]=keys[m].second;row_to_morton[order[m]]=m;}
  for(int m=0;m<n;++m){auto c=coord[order[m]];for(int dir=0;dir<8;++dir){auto x=c;int ax=dir/2;x[ax]=(x[ax]+(dir%2?1:side-1))%side;nbr[m][dir]=row_to_morton[tile_index(x[0],x[1],x[2],x[3],side)];}}
 }
};
static std::vector<P4> run_morton19(const std::vector<P4>&src,const std::vector<P4>&in,int side,int it,const Masks&m,const Layout19&L){
 auto q=src;for(int t=0;t<it;++t){std::vector<P4>next(q.size());
  for(int i=0;i<L.n;++i){auto c=L.coord[L.order[i]];int a=c[0],b=c[1],cc=c[2],d=c[3];P4 v=pxor(q[i],in[i]);
   for(int dir=0;dir<8;++dir){int axis=dir/2,extent=EXT[axis],stride=STR[axis];P4 term{};const P4&neighbour=q[L.nbr[i][dir]];
    for(int bit=0;bit<4;++bit){U64 shifted=dir%2?plus_axis(q[i][bit],neighbour[bit],m.first[axis],stride,extent):minus_axis(q[i][bit],neighbour[bit],m.last[axis],stride,extent);term[bit]=shifted;}
    v=pxor(v,mul_const(term,coefficient(a,b,cc,d,dir)));
   }next[i]=sbox(v);
  }q.swap(next);
 }return q;
}
static double median19(std::vector<double>v){std::sort(v.begin(),v.end());return v[v.size()/2];}
int main(int argc,char**argv){
 int side=12,iters=8,reps=9;bool smoke=false;
 for(int i=1;i<argc;++i){std::string x=argv[i];if(x=="--smoke")smoke=true;else if(x=="--tiles"&&i+1<argc)side=std::atoi(argv[++i]);else if(x=="--iterations"&&i+1<argc)iters=std::atoi(argv[++i]);else if(x=="--repeats"&&i+1<argc)reps=std::atoi(argv[++i]);}
 if(smoke){side=2;iters=2;reps=3;}if(side<2||iters<1||reps<3)return 2;
 int n=side*side*side*side;std::vector<P4>state(n),input(n);uint32_t seed=0x4d463432u;
 for(int i=0;i<n;++i){Grid g{},x{};for(int k=0;k<64;++k){seed=seed*1664525u+1013904223u;g[k]=(seed>>24)&15;seed=seed*1664525u+1013904223u;x[k]=(seed>>24)&15;}state[i]=enc(g);input[i]=enc(x);}
 Masks masks;init_mul();Layout19 layout(side);
 std::vector<P4>sm(n),im(n);for(int m=0;m<n;++m){sm[m]=state[layout.order[m]];im[m]=input[layout.order[m]];}
 auto expected=run_bits(state,input,side,iters,masks),got=run_morton19(sm,im,side,iters,masks,layout);
 for(int m=0;m<n;++m)if(dec(got[m])!=dec(expected[layout.order[m]])){std::cerr<<"Morton exactness mismatch at "<<m<<"\n";return 3;}
 auto bench=[&](bool morton){std::vector<double>v;for(int r=0;r<reps;++r){auto a=Clock::now();auto out=morton?run_morton19(sm,im,side,iters,masks,layout):run_bits(state,input,side,iters,masks);sink19+=checksum19(out);auto b=Clock::now();v.push_back(std::chrono::duration<double,std::milli>(b-a).count());}return median19(v);};
 double row=bench(false),mort=bench(true);
 std::cout<<std::fixed<<std::setprecision(6)<<"{\"experiment\":\"pass19_4d_morton_tile_order\",\"tiles_per_axis\":"<<side<<",\"nodes\":"<<n*64<<",\"iterations\":"<<iters<<",\"repeats\":"<<reps<<",\"exact_match\":true,\"row_major_ms\":"<<row<<",\"morton_ms\":"<<mort<<",\"row_over_morton\":"<<row/mort<<",\"state_bytes\":"<<n*32<<",\"checksum\":"<<sink19<<"}\n";
}
