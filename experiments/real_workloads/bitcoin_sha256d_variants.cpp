#include <openssl/sha.h>
#include <array>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>

using Clock = std::chrono::steady_clock;
using BWord = std::array<uint64_t,32>;
using Block = std::array<BWord,16>;
using State = std::array<BWord,8>;
static constexpr uint32_t K[64] = {
0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
static inline BWord bxor(const BWord&a,const BWord&b){BWord r;for(int i=0;i<32;i++)r[i]=a[i]^b[i];return r;}
static inline BWord band(const BWord&a,const BWord&b){BWord r;for(int i=0;i<32;i++)r[i]=a[i]&b[i];return r;}
static inline BWord bnot(const BWord&a){BWord r;for(int i=0;i<32;i++)r[i]=~a[i];return r;}
static inline BWord choose(const BWord&x,const BWord&y,const BWord&z){return bxor(band(x,y),band(bnot(x),z));}
static inline BWord majority(const BWord&x,const BWord&y,const BWord&z){return bxor(bxor(band(x,y),band(x,z)),band(y,z));}
static inline BWord rotr(const BWord&a,int n){BWord r;for(int i=0;i<32;i++)r[i]=a[(i+n)&31];return r;}
static inline BWord shr(const BWord&a,int n){BWord r{};for(int i=0;i<32-n;i++)r[i]=a[i+n];return r;}
static int add_mode=0; // 0=ripple, 1=parallel-prefix, 2=4-bit block carry-lookahead
static bool use_csa=false;
static inline BWord add_ripple(const BWord&a,const BWord&b){
  BWord r; uint64_t carry=0;
  for(int i=0;i<32;i++){uint64_t p=a[i]^b[i];r[i]=p^carry;carry=(a[i]&b[i])|(p&carry);}
  return r;
}
static inline BWord add_prefix(const BWord&a,const BWord&b){
  BWord p{},g{},bitprop{};
  for(int i=0;i<32;i++){bitprop[i]=a[i]^b[i];p[i]=bitprop[i];g[i]=a[i]&b[i];}
  for(int d=1;d<32;d<<=1){
    auto oldp=p; auto oldg=g;
    for(int i=d;i<32;i++){g[i]=oldg[i]|(oldp[i]&oldg[i-d]);p[i]=oldp[i]&oldp[i-d];}
  }
  BWord r{};
  for(int i=0;i<32;i++)r[i]=bitprop[i]^(i?g[i-1]:uint64_t(0));
  return r;
}
static inline BWord add_block4(const BWord&a,const BWord&b){
  BWord p{},g{},r{};for(int i=0;i<32;i++){p[i]=a[i]^b[i];g[i]=a[i]&b[i];}
  uint64_t carry=0;
  for(int base=0;base<32;base+=4){
    const uint64_t cin=carry;
    uint64_t local=cin;
    for(int j=0;j<4;j++){int i=base+j;r[i]=p[i]^local;local=g[i]|(p[i]&local);}
    const uint64_t pg=p[base]&p[base+1]&p[base+2]&p[base+3];
    const uint64_t gg=g[base+3]|(p[base+3]&g[base+2])|
      (p[base+3]&p[base+2]&g[base+1])|
      (p[base+3]&p[base+2]&p[base+1]&g[base]);
    carry=gg|(pg&cin);
  }
  return r;
}
static inline BWord add(const BWord&a,const BWord&b){
  if(add_mode==1)return add_prefix(a,b);
  if(add_mode==2)return add_block4(a,b);
  return add_ripple(a,b);
}
static inline void csa3(const BWord&a,const BWord&b,const BWord&c,BWord&s,BWord&carry){
  s=bxor(bxor(a,b),c);
  BWord maj=majority(a,b,c);
  carry={};
  for(int i=1;i<32;i++)carry[i]=maj[i-1];
}
static inline BWord add4(const BWord&a,const BWord&b,const BWord&c,const BWord&d){
  if(!use_csa)return add(add(add(a,b),c),d);
  BWord s1,c1,s2,c2;
  csa3(a,b,c,s1,c1);csa3(s1,c1,d,s2,c2);
  return add(s2,c2);
}
static inline BWord add5(const BWord&a,const BWord&b,const BWord&c,const BWord&d,const BWord&e){
  if(!use_csa)return add(add(add(add(a,b),c),d),e);
  BWord s1,c1,s2,c2,s3,c3;
  csa3(a,b,c,s1,c1);csa3(s1,c1,d,s2,c2);csa3(s2,c2,e,s3,c3);
  return add(s3,c3);
}
static inline BWord small0(const BWord&x){return bxor(bxor(rotr(x,7),rotr(x,18)),shr(x,3));}
static inline BWord small1(const BWord&x){return bxor(bxor(rotr(x,17),rotr(x,19)),shr(x,10));}
static inline BWord big0(const BWord&x){return bxor(bxor(rotr(x,2),rotr(x,13)),rotr(x,22));}
static inline BWord big1(const BWord&x){return bxor(bxor(rotr(x,6),rotr(x,11)),rotr(x,25));}
static BWord constant_word(uint32_t v){BWord r;for(int i=0;i<32;i++)r[i]=(v>>i)&1?~uint64_t(0):0;return r;}
static Block pack_block(const std::array<std::array<uint8_t,64>,64>& bytes){
  Block b{};
  for(int lane=0;lane<64;lane++)for(int w=0;w<16;w++){
    uint32_t v=(uint32_t(bytes[lane][w*4])<<24)|(uint32_t(bytes[lane][w*4+1])<<16)|(uint32_t(bytes[lane][w*4+2])<<8)|bytes[lane][w*4+3];
    for(int bit=0;bit<32;bit++)if((v>>bit)&1)b[w][bit]|=uint64_t(1)<<lane;
  }
  return b;
}
static State initial_state(){
  const uint32_t iv[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
  State s;for(int i=0;i<8;i++)s[i]=constant_word(iv[i]);return s;
}
static State compress(const State& input,const Block& block){
  BWord w[64];for(int i=0;i<16;i++)w[i]=block[i];
  for(int i=16;i<64;i++)w[i]=add4(small1(w[i-2]),w[i-7],small0(w[i-15]),w[i-16]);
  BWord a=input[0],b=input[1],c=input[2],d=input[3],e=input[4],f=input[5],g=input[6],h=input[7];
  for(int i=0;i<64;i++){
    BWord t1=add5(h,big1(e),choose(e,f,g),constant_word(K[i]),w[i]);
    BWord t2=add(big0(a),majority(a,b,c));
    h=g;g=f;f=e;e=add(d,t1);d=c;c=b;b=a;a=add(t1,t2);
  }
  State out;out[0]=add(input[0],a);out[1]=add(input[1],b);out[2]=add(input[2],c);out[3]=add(input[3],d);
  out[4]=add(input[4],e);out[5]=add(input[5],f);out[6]=add(input[6],g);out[7]=add(input[7],h);return out;
}
static std::array<uint8_t,32> extract_digest(const State&s,int lane){
  std::array<uint8_t,32> d{};
  for(int w=0;w<8;w++){uint32_t v=0;for(int bit=0;bit<32;bit++)if((s[w][bit]>>lane)&1)v|=uint32_t(1)<<bit;
    d[w*4]=uint8_t(v>>24);d[w*4+1]=uint8_t(v>>16);d[w*4+2]=uint8_t(v>>8);d[w*4+3]=uint8_t(v);}
  return d;
}
static std::array<uint8_t,76> genesis_prefix(){
  const char* hex="0100000000000000000000000000000000000000000000000000000000000000000000003ba3edfd7a7b12b27ac72c3e67768f617fc81bc3888a51323a9fb8aa4b1e5e4a29ab5f49ffff001d";
  auto nib=[](char c)->uint8_t{return c>='0'&&c<='9'?uint8_t(c-'0'):uint8_t(c-'a'+10);};
  std::array<uint8_t,76> out{};for(int i=0;i<76;i++)out[i]=uint8_t((nib(hex[2*i])<<4)|nib(hex[2*i+1]));return out;
}
static State cached_midstate(){
  static const State mid=[](){
    std::array<std::array<uint8_t,64>,64> block0{};
    const auto prefix=genesis_prefix();
    for(int lane=0;lane<64;lane++)std::copy(prefix.begin(),prefix.begin()+64,block0[lane].begin());
    return compress(initial_state(),pack_block(block0));
  }();
  return mid;
}
static std::array<std::array<uint8_t,32>,64> bitplane_batch(const uint32_t* nonce_values,bool reuse_midstate){
  std::array<std::array<uint8_t,80>,64> headers{};
  const auto prefix=genesis_prefix();
  for(int lane=0;lane<64;lane++){
    std::copy(prefix.begin(),prefix.end(),headers[lane].begin());
    uint32_t nonce=nonce_values[lane];
    headers[lane][76]=uint8_t(nonce);headers[lane][77]=uint8_t(nonce>>8);
    headers[lane][78]=uint8_t(nonce>>16);headers[lane][79]=uint8_t(nonce>>24);
  }
  // SHA-256(header): 80 bytes => two 512-bit blocks.
  std::array<std::array<uint8_t,64>,64> block0{},block1{};
  for(int lane=0;lane<64;lane++){
    std::copy(headers[lane].begin(),headers[lane].begin()+64,block0[lane].begin());
    std::copy(headers[lane].begin()+64,headers[lane].end(),block1[lane].begin());
    block1[lane][16]=0x80; block1[lane][62]=0x02; block1[lane][63]=0x80; // 640-bit message length
  }
  State mid=reuse_midstate?cached_midstate():compress(initial_state(),pack_block(block0));
  State first_digest=compress(mid,pack_block(block1));
  // SHA-256(first_digest): 32-byte message => one padded block.
  std::array<std::array<uint8_t,64>,64> finalblock{};
  for(int lane=0;lane<64;lane++){
    for(int w=0;w<8;w++){
      uint32_t v=0;for(int bit=0;bit<32;bit++)if((first_digest[w][bit]>>lane)&1)v|=uint32_t(1)<<bit;
      finalblock[lane][w*4]=uint8_t(v>>24);finalblock[lane][w*4+1]=uint8_t(v>>16);
      finalblock[lane][w*4+2]=uint8_t(v>>8);finalblock[lane][w*4+3]=uint8_t(v);
    }
    finalblock[lane][32]=0x80; finalblock[lane][62]=0x01; // 256-bit length
  }
  State second_digest=compress(initial_state(),pack_block(finalblock));
  std::array<std::array<uint8_t,32>,64> out{};
  for(int lane=0;lane<64;lane++)out[lane]=extract_digest(second_digest,lane);
  return out;
}
static std::array<std::array<uint8_t,32>,64> bitplane_batch(uint32_t start,bool reuse_midstate){
  std::array<uint32_t,64> nonces{};
  for(uint32_t lane=0;lane<64;lane++)nonces[lane]=start+lane;
  return bitplane_batch(nonces.data(),reuse_midstate);
}
static std::array<uint8_t,32> openssl_hash(uint32_t nonce){
  uint8_t header[80]{};const auto prefix=genesis_prefix();std::copy(prefix.begin(),prefix.end(),header);
  header[76]=uint8_t(nonce);header[77]=uint8_t(nonce>>8);header[78]=uint8_t(nonce>>16);header[79]=uint8_t(nonce>>24);
  uint8_t first[SHA256_DIGEST_LENGTH];std::array<uint8_t,32> second{};
  SHA256(header,sizeof(header),first);SHA256(first,sizeof(first),second.data());return second;
}
template<class Fn> static double elapsed(volatile uint64_t& sink,Fn fn){
  auto t=Clock::now();fn();auto e=Clock::now();sink++;return std::chrono::duration<double>(e-t).count();
}

static volatile uint64_t benchmark_sink=0;
static double run_plane(uint32_t count,int mode,bool csa,bool reuse){
  add_mode=mode;use_csa=csa;
  uint64_t checksum=0;
  auto t=Clock::now();
  for(uint32_t i=0;i<count;i+=64){
    const auto batch=bitplane_batch(i,reuse);
    for(const auto& digest:batch)for(uint8_t byte:digest)checksum+=byte;
  }
  auto e=Clock::now();
  benchmark_sink+=checksum;
  return std::chrono::duration<double>(e-t).count();
}
static std::vector<std::array<uint8_t,32>> collect_plane(uint32_t count,int mode,bool csa,bool reuse){
  add_mode=mode;use_csa=csa;
  std::vector<std::array<uint8_t,32>> result;result.reserve(count);
  for(uint32_t i=0;i<count;i+=64){auto batch=bitplane_batch(i,reuse);result.insert(result.end(),batch.begin(),batch.end());}
  return result;
}
static double median3(std::array<double,3> v){std::sort(v.begin(),v.end());return v[1];}
int main(int argc,char**argv){
  const uint32_t count=argc>1?uint32_t(std::stoul(argv[1])):16384;
  if(count<64||count%64){std::cerr<<"count must be >=64 and divisible by 64\n";return 2;}
  const auto genesis=openssl_hash(2083236893U);
  const uint8_t expected[32]={0x6f,0xe2,0x8c,0x0a,0xb6,0xf1,0xb3,0x72,0xc1,0xa6,0xa2,0x46,0xae,0x63,0xf7,0x4f,0x93,0x1e,0x83,0x65,0xe1,0x5a,0x08,0x9c,0x68,0xd6,0x19,0x00,0x00,0x00,0x00,0x00};
  if(!std::equal(genesis.begin(),genesis.end(),expected)){std::cerr<<"OpenSSL genesis vector failed\n";return 1;}
  std::vector<std::array<uint8_t,32>> scalar(count);
  for(uint32_t i=0;i<count;i++)scalar[i]=openssl_hash(i);
  volatile uint64_t sink=0;
  std::array<double,3> openssl_times{};
  for(int r=0;r<3;r++){auto t=Clock::now();for(uint32_t i=0;i<count;i++)sink+=openssl_hash(i)[0];auto e=Clock::now();openssl_times[r]=std::chrono::duration<double>(e-t).count();}
  const double openssl_s=median3(openssl_times);
  struct Variant{const char*name;int mode;bool csa,mid;};
  const Variant variants[]={
    {"ripple_serial_recompute",0,false,false},
    {"ripple_serial_midstate",0,false,true},
    {"block4_serial_midstate",2,false,true},
    {"prefix_serial_midstate",1,false,true},
    {"ripple_csa_midstate",0,true,true},
    {"block4_csa_midstate",2,true,true},
    {"prefix_csa_midstate",1,true,true}
  };
  std::cout<<std::fixed<<std::setprecision(6)<<"workload=Bitcoin_header_SHA256d\nhashes="<<count
    <<"\nopenssl_median_seconds="<<openssl_s<<"\nopenssl_hashes_per_second="<<count/openssl_s<<"\n";
  for(const auto&v:variants){
    auto check=collect_plane(count,v.mode,v.csa,v.mid);
    if(check!=scalar){for(size_t i=0;i<count;i++)if(check[i]!=scalar[i]){std::cerr<<"Mismatch "<<v.name<<" nonce "<<i<<"\n";break;}return 1;}
    std::array<double,3> times{};
    for(int r=0;r<3;r++)times[r]=run_plane(count,v.mode,v.csa,v.mid);
    const double seconds=median3(times);
    std::cout<<v.name<<"_seconds="<<seconds<<"\n"<<v.name<<"_hashes_per_second="<<count/seconds
      <<"\n"<<v.name<<"_over_openssl="<<openssl_s/seconds<<"x\n"<<v.name<<"_exact=PASS\n";
  }
  std::cout<<"known_genesis_vector=PASS\nall_variants_exact=PASS\n";
  return 0;
}
