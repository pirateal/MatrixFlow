// MatrixFlow L3 computational-fabric worker.
// Persistent cache-sized working set; measured L3 is not reserved cache or RAM swap.
#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
namespace fs=std::filesystem;
using clock_type=std::chrono::steady_clock;
static constexpr std::uint64_t MIN_SET=32ull*1024*1024, MAX_SET=384ull*1024*1024;
static std::string read_text(const fs::path&p){std::ifstream f(p);std::string s;if(f)std::getline(f,s);return s;}
static std::uint64_t parse_size_bytes(const std::string&s){
 if(s.empty())return 0;std::size_t used=0;double v=std::stod(s,&used);
 char c=used<s.size()?char(std::toupper(static_cast<unsigned char>(s[used]))):'B';
 double m=c=='K'?1024.0:c=='M'?1048576.0:c=='G'?1073741824.0:1.0;
 return static_cast<std::uint64_t>(v*m);
}
static std::uint64_t report_cache(){
 std::uint64_t l3=0;fs::path root("/sys/devices/system/cpu/cpu0/cache");
 std::cout<<"cpu_identity=";
 {std::ifstream f("/proc/cpuinfo");std::string line;while(std::getline(f,line))if(line.rfind("model name",0)==0){std::cout<<line.substr(line.find(':')+1)<<"\n";break;}}
 if(fs::exists(root))for(const auto&idx:fs::directory_iterator(root)){
  if(!idx.is_directory())continue;
  auto level=read_text(idx.path()/"level"),type=read_text(idx.path()/"type");
  auto size=read_text(idx.path()/"size"),shared=read_text(idx.path()/"shared_cpu_list");
  if(!level.empty()){std::cout<<"cache_level="<<level<<" type="<<type<<" size="<<size<<" shared_cpus="<<shared<<"\n";if(level=="3")l3=std::max(l3,parse_size_bytes(size));}
 }
 std::cout<<"l3_bytes "<<l3<<"\n";return l3;
}
int main(int argc,char**argv){
 if(argc<3||argc>4){std::cerr<<"usage: cache_fabric_bench <worker-id> <output-file> [hold-seconds]\n";return 2;}
 int id=std::stoi(argv[1]),hold=argc==4?std::stoi(argv[3]):5;if(id<0||id>11||hold<1||hold>240)return 3;
 auto l3=report_cache();std::uint64_t setbytes=l3?std::min(MAX_SET,(l3*3)/4):MIN_SET;setbytes=std::max(MIN_SET,setbytes);
 std::size_t n=static_cast<std::size_t>(setbytes/(2*sizeof(float)));std::vector<float>a(n),b(n);
 for(std::size_t i=0;i<n;++i){a[i]=float((i*17u+3u)%101u)*0.001f;b[i]=float((i*29u+7u)%97u)*0.002f;}
 volatile double sink=0.0;std::uint64_t passes=0;auto begin=clock_type::now();
 do{double sums[8]={};std::size_t i=0;for(;i+7<n;i+=8)for(int k=0;k<8;++k)sums[k]+=double(a[i+k])*b[i+k];for(;i<n;++i)sums[0]+=double(a[i])*b[i];for(double v:sums)sink+=v;++passes;}
 while(std::chrono::duration<double>(clock_type::now()-begin).count()<hold);
 double seconds=std::chrono::duration<double>(clock_type::now()-begin).count(),gbps=double(setbytes)*double(passes)/seconds/1.0e9;
 std::ofstream out(argv[2]);if(!out)return 4;
 out<<std::setprecision(17)<<"worker "<<id<<"\nl3_bytes "<<l3<<"\nworking_set_bytes "<<setbytes<<"\npasses "<<passes<<"\nelapsed_seconds "<<seconds<<"\neffective_read_GBps "<<gbps<<"\nchecksum "<<double(sink)<<"\n";
 std::cout<<"worker="<<id<<" working_set_bytes="<<setbytes<<" passes="<<passes<<" elapsed_seconds="<<seconds<<" effective_read_GBps="<<gbps<<" checksum="<<double(sink)<<" status=PASS\n";
 return std::isfinite(double(sink))&&seconds>0?0:5;
}
