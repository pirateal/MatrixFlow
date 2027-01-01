#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>
struct Body { double x,y,z,vx,vy,vz; };
static std::uint64_t mix(std::uint64_t x) { x^=x>>30; x*=0xbf58476d1ce4e5b9ULL; x^=x>>27; x*=0x94d049bb133111ebULL; return x^(x>>31); }
int main() {
  constexpr int steps=80;
  for (const std::size_t n : {100000u,400000u,1600000u}) {
    std::vector<Body> b(n);
    for(std::size_t i=0;i<n;++i) { auto h=mix(i+0x9e3779b97f4a7c15ULL);
      b[i]={double(int(h&65535)-32768)/32768.0,double(int((h>>16)&65535)-32768)/32768.0,double(int((h>>32)&65535)-32768)/32768.0,
      double(int((h>>8)&1023)-512)*1e-6,double(int((h>>24)&1023)-512)*1e-6,double(int((h>>40)&1023)-512)*1e-6}; }
    auto t0=std::chrono::steady_clock::now();
    for(int s=0;s<steps;++s) for(auto& p:b) {
      const double ax=std::sin(p.y*1.7+p.z*0.3)*0.0008, ay=std::sin(p.z*1.3+p.x*0.2)*0.0008, az=std::sin(p.x*1.1+p.y*0.4)*0.0008;
      p.vx=(p.vx+ax)*0.9999; p.vy=(p.vy+ay)*0.9999; p.vz=(p.vz+az)*0.9999;
      p.x+=p.vx; p.y+=p.vy; p.z+=p.vz;
      if(p.x>2.0||p.x< -2.0)p.vx=-p.vx; if(p.y>2.0||p.y< -2.0)p.vy=-p.vy; if(p.z>2.0||p.z< -2.0)p.vz=-p.vz;
    }
    auto t1=std::chrono::steady_clock::now(); double checksum=0;
    for(const auto& p:b) checksum+=p.x*0.31+p.y*0.37+p.z*0.41;
    const double sec=std::chrono::duration<double>(t1-t0).count();
    std::cout<<std::fixed<<std::setprecision(6)<<"bodies="<<n<<" steps="<<steps<<" updates="<<(n*steps)<<" seconds="<<sec<<" updates_per_second="<<(double(n)*steps/sec)<<" checksum="<<checksum<<"\n";
  }
}