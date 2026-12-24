// Pass 17: sweep a 4D FP4 lattice through and beyond the hosted CPU's LLC.
#define main pass14_kernel_benchmark_main
#include "fp4_weighted_4d_mesh.cpp"
#undef main

static uint64_t cache_sink=0;
static uint64_t checksum_planes(const std::vector<P4>&v){uint64_t s=0;for(const auto&p:v)for(U64 x:p)s=(s*11400714819323198485ull)^x;return s;}
int main(int argc,char**argv){
 int reps=3,iters=1;bool smoke=false;
 for(int i=1;i<argc;++i){std::string x=argv[i];if(x=="--smoke")smoke=true;else if(x=="--repeats"&&i+1<argc)reps=std::atoi(argv[++i]);else if(x=="--iterations"&&i+1<argc)iters=std::atoi(argv[++i]);}
 std::vector<int>sides=smoke?std::vector<int>{2,3}:std::vector<int>{8,12,16,20,24,28,32,36,40};
 if(reps<1||iters<1)return 2;Masks masks;init_mul();
 std::cout<<"{\"experiment\":\"4d_fp4_llc_capacity_sweep\",\"cache_target_mib\":260,\"representation\":\"4xuint64_per_64_nodes\",\"estimated_peak_bytes_per_tile\":128,\"iterations\":"<<iters<<",\"results\":[";
 bool first=true;
 for(int side:sides){
  const size_t count=size_t(side)*side*side*side;
  if(count>size_t(3000000)){std::cerr<<"refusing oversized allocation\n";return 4;}
  std::vector<P4>state(count),input(count);uint32_t seed=0x17ca4e21u+side;
  for(size_t t=0;t<count;++t)for(int b=0;b<4;++b){seed=seed*1664525u+1013904223u;state[t][b]=(uint64_t(seed)<<32)|((uint64_t(seed*747796405u+2891336453u)));}
  for(size_t t=0;t<count;++t)for(int b=0;b<4;++b){seed=seed*1664525u+1013904223u;input[t][b]=(uint64_t(seed)<<32)|uint64_t(seed*277803737u+1013904223u);}
  auto work=[&](){auto out=run_bits(state,input,side,iters,masks);cache_sink+=checksum_planes(out);};
  work();std::vector<double>times;for(int r=0;r<reps;++r){auto a=Clock::now();work();auto b=Clock::now();times.push_back(std::chrono::duration<double,std::milli>(b-a).count());}
  double ms=med(times);size_t peak=count*128,one=count*32;
  if(!first)std::cout<<",";first=false;
  std::cout<<"{\"tiles_per_axis\":"<<side<<",\"tiles\":"<<count<<",\"nodes\":"<<count*64<<",\"estimated_peak_working_set_bytes\":"<<peak<<",\"estimated_peak_working_set_mib\":"<<double(peak)/(1024.0*1024.0)<<",\"state_plane_bytes\":"<<one<<",\"median_ms\":"<<std::fixed<<std::setprecision(3)<<ms<<",\"node_iterations_per_second\":"<<std::setprecision(0)<<(double(count)*64*iters)/(ms/1000.0)<<"}";
  std::cerr<<"completed side="<<side<<" working_set_MiB="<<double(peak)/(1024.0*1024.0)<<" median_ms="<<ms<<"\n";
  state.clear();input.clear();
 }
 std::cout<<"],\"checksum\":"<<cache_sink<<"}\n";
}
