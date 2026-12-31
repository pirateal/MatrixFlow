#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
using Clock = std::chrono::steady_clock;
static uint64_t splitmix64(uint64_t &x) {
  uint64_t z=(x+=0x9e3779b97f4a7c15ULL); z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
  z=(z^(z>>27))*0x94d049bb133111ebULL; return z^(z>>31);
}
static std::vector<uint8_t> initial_state(size_t n) {
  std::vector<uint8_t> a(n); uint64_t seed=0x4d6174726978466cULL;
  for(auto &v:a) v=static_cast<uint8_t>(splitmix64(seed)&1);
  return a;
}
static void step_scalar(const std::vector<uint8_t>& in,std::vector<uint8_t>& out) {
  const size_t n=in.size();
  out[0]=static_cast<uint8_t>(in[n-1]^(in[0]|in[1]));
  for(size_t i=1;i+1<n;++i) out[i]=static_cast<uint8_t>(in[i-1]^(in[i]|in[i+1]));
  out[n-1]=static_cast<uint8_t>(in[n-2]^(in[n-1]|in[0]));
}
static std::vector<uint64_t> pack_bits(const std::vector<uint8_t>& a) {
  std::vector<uint64_t> p(a.size()/64,0);
  for(size_t i=0;i<a.size();++i) if(a[i]) p[i>>6]|=uint64_t{1}<<(i&63);
  return p;
}
static std::vector<uint8_t> unpack_bits(const std::vector<uint64_t>& p,size_t n) {
  std::vector<uint8_t> a(n);
  for(size_t i=0;i<n;++i) a[i]=(p[i>>6]>>(i&63))&1;
  return a;
}
static void step_bitplane(const std::vector<uint64_t>& in,std::vector<uint64_t>& out) {
  const size_t n=in.size();
  for(size_t w=0;w<n;++w) {
    const uint64_t c=in[w], prev=in[w==0?n-1:w-1], next=in[w+1==n?0:w+1];
    const uint64_t left=(c<<1)|(prev>>63), right=(c>>1)|(next<<63);
    out[w]=left^(c|right);
  }
}
template<class Fn> static double median_seconds(Fn fn,int repeats) {
  std::vector<double> s;
  for(int i=0;i<repeats;++i) { auto a=Clock::now(); fn(); auto b=Clock::now(); s.push_back(std::chrono::duration<double>(b-a).count()); }
  std::sort(s.begin(),s.end()); return s[s.size()/2];
}
static uint64_t hash_bytes(const std::vector<uint8_t>& a) {
  uint64_t h=1469598103934665603ULL;
  for(uint8_t v:a){h^=v;h*=1099511628211ULL;}
  return h;
}
static void render_ppm(const std::string& path,size_t width,size_t height) {
  std::vector<uint8_t> row(width,0); row[width/2]=1; std::vector<uint8_t> next(width); std::ofstream f(path,std::ios::binary);
  f<<"P6\n"<<width<<" "<<height<<"\n255\n";
  for(size_t y=0;y<height;++y) {
    for(uint8_t v:row) { const unsigned char rgb[3]={static_cast<unsigned char>(v?245:8),static_cast<unsigned char>(v?245:8),static_cast<unsigned char>(v?245:8)}; f.write(reinterpret_cast<const char*>(rgb),3); }
    step_scalar(row,next); row.swap(next);
  }
}
int main(int argc,char** argv) {
  const size_t cells=argc>1?std::stoull(argv[1]):32768, generations=argc>2?std::stoull(argv[2]):4096;
  const int repeats=argc>3?std::stoi(argv[3]):7;
  if(cells<128||cells%64||generations<1||repeats<3){std::cerr<<"Usage: rule30_bench [cells multiple of 64] [generations] [repeats>=3]\n";return 2;}
  const auto initial=initial_state(cells); std::vector<uint8_t> sa(cells),sb(cells),sf,pf;
  std::vector<uint64_t> pa=pack_bits(initial),pb(pa.size());
  const double scalar=median_seconds([&]{sa=initial;for(size_t g=0;g<generations;++g){step_scalar(sa,sb);sa.swap(sb);}sf=sa;},repeats);
  const double plane=median_seconds([&]{pa=pack_bits(initial);for(size_t g=0;g<generations;++g){step_bitplane(pa,pb);pa.swap(pb);}pf=unpack_bits(pa,cells);},repeats);
  if(sf!=pf){std::cerr<<"FAIL: scalar and bit-plane states differ\n";return 1;}
  const double updates=static_cast<double>(cells)*generations, speedup=scalar/plane; const uint64_t digest=hash_bytes(sf);
  std::cout<<std::fixed<<std::setprecision(6)<<"workload=Rule30_1D\ncells="<<cells<<"\ngenerations="<<generations<<"\nrepeats="<<repeats
    <<"\nscalar_median_seconds="<<scalar<<"\nbitplane_median_seconds="<<plane
    <<"\nscalar_cell_updates_per_second="<<std::setprecision(0)<<updates/scalar
    <<"\nbitplane_cell_updates_per_second="<<updates/plane<<"\nspeedup="<<std::setprecision(3)<<speedup<<"x\n"
    <<"final_state_fnv1a64=0x"<<std::hex<<digest<<std::dec<<"\ncorrectness=PASS\n";
  std::ofstream j("rule30-result.json"); j<<std::setprecision(12)<<"{\n  \"workload\": \"Rule 30 1D cellular automaton\",\n  \"cells\": "<<cells
    <<",\n  \"generations\": "<<generations<<",\n  \"repeats\": "<<repeats<<",\n  \"scalar_median_seconds\": "<<scalar
    <<",\n  \"bitplane_median_seconds\": "<<plane<<",\n  \"speedup\": "<<speedup<<",\n  \"final_state_fnv1a64\": \""<<std::hex<<digest<<std::dec<<"\",\n  \"correctness\": \"PASS\"\n}\n";
  render_ppm("rule30-demo.ppm",1024,1024); return 0;
}
