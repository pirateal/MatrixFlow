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
static inline BWord add(const BWord&a,const BWord&b){
  BWord r; uint64_t carry=0;
  for(int i=0;i<32;i++){uint64_t p=a[i]^b[i];r[i]=p^carry;carry=(a[i]&b[i])|(p&carry);}
  return r;
}
static inline BWord add5(const BWord&a,const BWord&b,const BWord&c,const BWord&d,const BWord&e){return add(add(add(add(a,b),c),d),e);}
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
  for(int i=16;i<64;i++)w[i]=add5(small1(w[i-2]),w[i-7],small0(w[i-15]),w[i-16],constant_word(0));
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
static std::vector<std::array<uint8_t,32>> bitplane_batch(uint32_t start){
  std::array<std::array<uint8_t,64>,64> raw{};
  for(int lane=0;lane<64;lane++){
    // Bitcoin genesis header, serialized in wire order; nonce is little-endian.
    const uint8_t prefix[76]={
      0x01,0x00,0x00,0x00,
      0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
      0x3b,0xa3,0xed,0xfd,0x7a,0x7b,0x12,0xb2,0x7a,0xc7,0x2c,0x3e,0x67,0x76,0x8f,0x61,
      0x7f,0xc8,0x1b,0xc3,0x88,0x8a,0x51,0x32,0x3a,0x9f,0xb8,0xaa,0x4b,0x1e,0x5e,0x4a,
      0x29,0xab,0x5f,0x49,0xff,0xff,0x00,0x1d};
    std::copy(prefix,prefix+76,raw[lane].begin());
    uint32_t nonce=start+uint32_t(lane);
    raw[lane][76]=uint8_t(nonce);raw[lane][77]=uint8_t(nonce>>8);raw[lane][78]=uint8_t(nonce>>16);raw[lane][79]=uint8_t(nonce>>24);
  }
  // First SHA-256: 80-byte header, two compression blocks.
  Block b0=pack_block(raw); State s=compress(initial_state(),b0);
  std::array<std::array<uint8_t,64>,64> second{};
  for(int lane=0;lane<64;lane++){
    for(int w=0;w<8;w++){
      uint32_t v=0;for(int bit=0;bit<32;bit++)if((s[w][bit]>>lane)&1)v|=uint32_t(1)<<bit;
      second[lane][w*4]=uint8_t(v>>24);second[lane][w*4+1]=uint8_t(v>>16);second[lane][w*4+2]=uint8_t(v>>8);second[lane][w*4+3]=uint8_t(v);
    }
    second[lane][32]=0x80;second[lane][62]=0x01; // 256-bit length, big-endian
  }
  Block b1=pack_block(second);State s2=compress(s,b1);
  // SHA-256 of the 32-byte first digest: one padded block.
  std::array<std::array<uint8_t,64>,64> finalblock{};
  for(int lane=0;lane<64;lane++){
    for(int w=0;w<8;w++){
      uint32_t v=0;for(int bit=0;bit<32;bit++)if((s2[w][bit]>>lane)&1)v|=uint32_t(1)<<bit;
      finalblock[lane][w*4]=uint8_t(v>>24);finalblock[lane][w*4+1]=uint8_t(v>>16);finalblock[lane][w*4+2]=uint8_t(v>>8);finalblock[lane][w*4+3]=uint8_t(v);
    }
    finalblock[lane][32]=0x80;finalblock[lane][62]=0x01;
  }
  State s3=compress(initial_state(),pack_block(finalblock));
  std::vector<std::array<uint8_t,32>> out(64);for(int lane=0;lane<64;lane++)out[lane]=extract_digest(s3,lane);return out;
}
static std::array<uint8_t,32> openssl_hash(uint32_t nonce){
  uint8_t header[80]={
    0x01,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0x3b,0xa3,0xed,0xfd,0x7a,0x7b,0x12,0xb2,0x7a,0xc7,0x2c,0x3e,0x67,0x76,0x8f,0x61,
    0x7f,0xc8,0x1b,0xc3,0x88,0x8a,0x51,0x32,0x3a,0x9f,0xb8,0xaa,0x4b,0x1e,0x5e,0x4a,
    0x29,0xab,0x5f,0x49,0xff,0xff,0x00,0x1d,0,0,0,0};
  header[76]=uint8_t(nonce);header[77]=uint8_t(nonce>>8);header[78]=uint8_t(nonce>>16);header[79]=uint8_t(nonce>>24);
  uint8_t first[SHA256_DIGEST_LENGTH];std::array<uint8_t,32> second{};
  SHA256(header,sizeof(header),first);SHA256(first,sizeof(first),second.data());return second;
}
static double elapsed(volatile uint64_t& sink,auto fn){
  auto t=Clock::now();fn();auto e=Clock::now();sink++;return std::chrono::duration<double>(e-t).count();
}
int main(int argc,char**argv){
  const uint32_t count=argc>1?uint32_t(std::stoul(argv[1])):4096;
  if(count<64||count%64){std::cerr<<"count must be >=64 and divisible by 64\n";return 2;}
  // Genesis block known-answer test (nonce 2083236893).
  const auto genesis=openssl_hash(2083236893U);
  const uint8_t expected[32]={0x6f,0xe2,0x8c,0x0a,0xb6,0xf1,0xb3,0x72,0xc1,0xa6,0xe4,0x46,0x46,0x3e,0x76,0xf8,0x93,0xe0,0x8a,0x19,0x65,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00};
  if(!std::equal(genesis.begin(),genesis.end(),expected)){std::cerr<<"OpenSSL genesis header vector failed\n";return 1;}
  std::vector<std::array<uint8_t,32>> scalar(count),plane;
  volatile uint64_t sink=0;
  double scalar_s=elapsed(sink,[&]{for(uint32_t i=0;i<count;i++)scalar[i]=openssl_hash(i);});
  double plane_s=elapsed(sink,[&]{plane.clear();for(uint32_t i=0;i<count;i+=64){auto batch=bitplane_batch(i);plane.insert(plane.end(),batch.begin(),batch.end());}});
  if(plane!=scalar){for(size_t i=0;i<count;i++)if(plane[i]!=scalar[i]){std::cerr<<"Mismatch nonce "<<i<<"\n";break;}return 1;}
  std::cout<<std::fixed<<std::setprecision(6)<<"workload=Bitcoin_header_SHA256d\nhashes="<<count
    <<"\nopenssl_seconds="<<scalar_s<<"\nbitplane_seconds="<<plane_s
    <<"\nopenssl_hashes_per_second="<<count/scalar_s<<"\nbitplane_hashes_per_second="<<count/plane_s
    <<"\nbitplane_over_openssl="<<scalar_s/plane_s<<"x\nknown_genesis_vector=PASS\nall_nonce_hashes_exact=PASS\n";
  return 0;
}
