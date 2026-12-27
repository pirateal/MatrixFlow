#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
using Clock=std::chrono::steady_clock;
constexpr size_t M=1024*1024;
template<class T> inline void do_not_optimize(const T& value){ asm volatile("" : : "g"(value) : "memory"); }
double secs(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double>(b-a).count();}
uint64_t rngstep(uint64_t&x){x^=x<<13;x^=x>>7;x^=x<<17;return x;}
std::string cpu(){std::ifstream f("/proc/cpuinfo");std::string s;while(std::getline(f,s)){auto p=s.find("model name");if(p!=s.npos)return s.substr(s.find(':')+2);}return "unknown";}
size_t cache_line_bytes(){std::ifstream f("/sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size");size_t n=64;if(f>>n && n>=8 && n%8==0)return n;return 64;}
void parallel_read(const std::vector<uint64_t>&a,double d,std::ostringstream&o){
 unsigned available=std::max(1u,std::thread::hardware_concurrency());
 std::vector<unsigned> counts{1}; if(available>=2)counts.push_back(2);if(available>=4)counts.push_back(4);
 o<<"[";bool first=true;
 for(unsigned count:counts){
  std::atomic<unsigned> ready{0};std::atomic<bool> go{false},stop{false};
  std::vector<uint64_t> passes(count),sums(count);std::vector<size_t> line_counts(count);std::vector<std::thread>threads;size_t n=a.size();size_t line_bytes=cache_line_bytes();size_t stride=std::max<size_t>(1,line_bytes/sizeof(uint64_t));
  for(unsigned id=0;id<count;id++)threads.emplace_back([&,id]{
   size_t begin=n*id/count,end=n*(id+1)/count;line_counts[id]=(end-begin+stride-1)/stride;ready.fetch_add(1,std::memory_order_release);
   while(!go.load(std::memory_order_acquire))std::this_thread::yield();
   do{uint64_t local=0;for(size_t i=begin;i<end;i+=stride)local+=a[i];sums[id]^=local;++passes[id];}
   while(!stop.load(std::memory_order_relaxed));
  });
  while(ready.load(std::memory_order_acquire)<count)std::this_thread::yield();
  auto start=Clock::now();auto deadline=start+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(d));
  go.store(true,std::memory_order_release);while(Clock::now()<deadline)std::this_thread::yield();
  stop.store(true,std::memory_order_release);go.store(false,std::memory_order_release);for(auto&t:threads)t.join();
  uint64_t total=std::accumulate(passes.begin(),passes.end(),uint64_t(0));
  volatile uint64_t checksum=std::accumulate(sums.begin(),sums.end(),uint64_t(0));
  double elapsed=secs(start,Clock::now());double bytes=0;for(unsigned id=0;id<count;id++)bytes+=double(passes[id])*double(line_counts[id])*double(line_bytes);

  if(!first)o<<",";first=false;
  o<<"{\"threads\":"<<count<<",\"cacheline_read_gbs\":"<<std::fixed<<std::setprecision(3)<<bytes/elapsed/1e9
   <<",\"cache_line_bytes\":"<<line_bytes<<",\"passes\":"<<total<<",\"checksum\":"<<checksum<<"}";
 }
 o<<"]";
}
void memory_point(size_t mib,double d,std::ostringstream&o){
  size_t n=mib*M/8;std::vector<uint64_t>a(n);uint64_t seed=0x9e3779b97f4a7c15ull;for(auto&x:a)x=rngstep(seed);
  size_t line_bytes=cache_line_bytes();size_t stride=std::max<size_t>(1,line_bytes/sizeof(uint64_t));size_t lines=(n+stride-1)/stride;
  uint64_t passes=0,read_checksum=0;auto t=Clock::now();do{uint64_t pass_sum=0;for(size_t i=0;i<n;i+=stride)pass_sum+=a[i];read_checksum+=pass_sum;++passes;do_not_optimize(read_checksum);}while(secs(t,Clock::now())<d);auto e=Clock::now();double read=double(passes)*double(lines)*double(line_bytes)/secs(t,e)/1e9;
  uint64_t write_checksum=0;passes=0;t=Clock::now();do{uint64_t pass_sum=0;for(size_t i=0;i<n;i+=stride){a[i]+=17;pass_sum^=a[i];}write_checksum+=pass_sum;++passes;do_not_optimize(write_checksum);}while(secs(t,Clock::now())<d);e=Clock::now();double write=double(passes)*double(lines)*16.0/secs(t,e)/1e9;
 std::vector<uint32_t>idx(1<<20);for(auto&x:idx)x=uint32_t(rngstep(seed)%n);uint64_t random_checksum=0;passes=0;t=Clock::now();do{uint64_t pass_sum=0;for(auto x:idx)pass_sum+=a[x];random_checksum+=pass_sum;++passes;do_not_optimize(random_checksum);}while(secs(t,Clock::now())<d);e=Clock::now();double random=double(passes)*idx.size()/secs(t,e)/1e6;
  std::ostringstream parallel;if(mib==256)parallel_read(a,d,parallel);else parallel<<"[]";o<<"{\"working_set_mib\":"<<mib<<",\"cacheline_read_gbs\":"<<read<<",\"read_checksum\":"<<read_checksum<<",\"read_modify_write_payload_gbs\":"<<write<<",\"read_modify_write_checksum\":"<<write_checksum<<",\"cache_line_bytes\":"<<line_bytes<<",\"random_gather_mops\":"<<random<<",\"random_gather_checksum\":"<<random_checksum<<",\"parallel_read\":"<<parallel.str()<<"}";
}
void pointer_point(size_t mib,double d,std::ostringstream&o){
 size_t n=mib*M/4;std::vector<uint32_t>p(n);std::iota(p.begin(),p.end(),0u);std::mt19937 gen(1234+mib);std::shuffle(p.begin(),p.end(),gen);std::vector<uint32_t>next(n);for(size_t i=0;i<n;i++)next[p[i]]=p[(i+1)%n];volatile uint32_t at=p[0];uint64_t steps=0;auto t=Clock::now();do{for(int i=0;i<1000000;i++)at=next[at];steps+=1000000;}while(secs(t,Clock::now())<d);o<<"{\"working_set_mib\":"<<mib<<",\"dependent_load_ns\":"<<secs(t,Clock::now())*1e9/steps<<"}";
}
std::string fp4(double d){
 size_t n=32*M;std::vector<uint8_t>v(n),p(n/2),r(n);uint64_t seed=987654321;for(auto&x:v)x=uint8_t(rngstep(seed)&15);auto t=Clock::now();for(size_t i=0;i<n;i+=2)p[i/2]=uint8_t(v[i]|(v[i+1]<<4));double pack=secs(t,Clock::now());t=Clock::now();for(size_t i=0;i<n;i+=2){uint8_t b=p[i/2];r[i]=b&15;r[i+1]=(b>>4)&15;}double unpack=secs(t,Clock::now());size_t bad=0;for(size_t i=0;i<n;i++)if(v[i]!=r[i])bad++;
 std::vector<uint8_t>b(p.size()),z(p.size()),g(p.size());for(auto&x:b)x=uint8_t(rngstep(seed));uint64_t rounds=0; t=Clock::now();do{for(size_t i=0;i<p.size();i++){unsigned a=p[i]&15,h=p[i]>>4,c=b[i]&15,e=b[i]>>4;z[i]=uint8_t(((a+c)&15)|(((h+e)&15)<<4));g[i]=uint8_t((a^c)|((h^e)<<4));}rounds++;do_not_optimize(z.data());do_not_optimize(g.data());}while(secs(t,Clock::now())<d);auto op_end=Clock::now();double rate=double(rounds)*p.size()*4/secs(t,op_end);uint64_t z_checksum=std::accumulate(z.begin(),z.end(),uint64_t(0));uint64_t gf2_checksum=std::accumulate(g.begin(),g.end(),uint64_t(0));
 std::ostringstream o;o<<"{\"nodes\":"<<n<<",\"packed_bytes\":"<<p.size()<<",\"pack_seconds\":"<<pack<<",\"unpack_seconds\":"<<unpack<<",\"roundtrip_mismatches\":"<<bad<<",\"z16_gf2_node_ops_s\":"<<rate<<",\"z16_checksum\":"<<z_checksum<<",\"gf2_checksum\":"<<gf2_checksum<<"}";return o.str();
}
std::string gemm(){
 std::ostringstream o;o<<"[";bool first=true;for(int n:{64,128,256}){std::vector<uint8_t>a(n*n),b(n*n);uint64_t seed=42;for(auto&x:a)x=uint8_t(rngstep(seed)&15);for(auto&x:b)x=uint8_t(rngstep(seed)&15);std::vector<int32_t>ref(n*n),c(n*n);for(int i=0;i<n;i++)for(int k=0;k<n;k++)for(int j=0;j<n;j++)ref[i*n+j]+=a[i*n+k]*b[k*n+j];double best=1e9;for(int rep=0;rep<3;rep++){std::fill(c.begin(),c.end(),0);auto t=Clock::now();for(int ii=0;ii<n;ii+=32)for(int jj=0;jj<n;jj+=32)for(int kk=0;kk<n;kk+=32)for(int i=ii;i<std::min(ii+32,n);i++)for(int k=kk;k<std::min(kk+32,n);k++)for(int j=jj;j<std::min(jj+32,n);j++)c[i*n+j]+=a[i*n+k]*b[k*n+j];best=std::min(best,secs(t,Clock::now()));}bool ok=c==ref;if(!first)o<<",";first=false;o<<"{\"n\":"<<n<<",\"tile\":32,\"seconds\":"<<best<<",\"mac_s\":"<<double(n)*n*n/best<<",\"exact\":"<<(ok?"true":"false")<<"}";if(!ok)return "[]";}o<<"]";return o.str();
}
int main(int argc,char**argv){
 bool quick=false;std::string file="cache-bench-report.json";for(int i=1;i<argc;i++){std::string s=argv[i];if(s=="--quick")quick=true;else if(s=="--output"&&i+1<argc)file=argv[++i];else return 2;}
 double d=quick?.08:.35;std::vector<int>sizes=quick?std::vector<int>{32,128,256}:std::vector<int>{32,64,128,192,256,320,384,448,480,512,640};std::ostringstream mem,ch;mem<<"[";for(size_t i=0;i<sizes.size();i++){if(i)mem<<",";memory_point(sizes[i],d,mem);}mem<<"]";ch<<"[";std::vector<int>ps=quick?std::vector<int>{16}:std::vector<int>{32,128,256};for(size_t i=0;i<ps.size();i++){if(i)ch<<",";pointer_point(ps[i],d,ch);}ch<<"]";
 std::string f=fp4(d),g=gemm();std::ostringstream r;r<<"{\"schema\":\"matrixflow.6975pc.cache-bench.v2\",\"cpu_model\":\""<<cpu()<<"\",\"logical_cpus\":"<<std::thread::hardware_concurrency()<<",\"working_set_sweep\":"<<mem.str()<<",\"dependent_random_latency\":"<<ch.str()<<",\"fp4_packing_z16_gf2\":"<<f<<",\"tiled_int4_like_gemm\":"<<g<<",\"interpretation\":\"Local guest-visible cache/compute microbenchmark; no distributed speedup claim.\"}";
 std::ofstream out(file);if(!out)return 2;out<<r.str()<<"\n";std::cout<<r.str()<<"\n";if(r.str().find("\"roundtrip_mismatches\":0")==std::string::npos||r.str().find("\"exact\":true")==std::string::npos)return 1;return 0;
}
