#define main matrixflow_sha256d_full_tournament_main
#include "bitcoin_sha256d_variants.cpp"
#undef main
#include <string>
static uint64_t consume_digest(const std::array<uint8_t,32>& d) {
  uint64_t x=0; for(uint8_t b:d) x=(x*1315423911u)^b; return x;
}
static double run_matrixflow(const std::vector<uint32_t>& nonces,uint64_t& checksum) {
  add_mode=0; use_csa=true; uint64_t sum=0; const auto begin=Clock::now();
  for(size_t i=0;i<nonces.size();i+=64) {
    const auto batch=bitplane_batch(nonces.data()+i,true);
    for(const auto& digest:batch) sum^=consume_digest(digest);
  }
  const auto end=Clock::now(); checksum^=sum;
  return std::chrono::duration<double>(end-begin).count();
}
static double run_openssl(const std::vector<uint32_t>& nonces,uint64_t& checksum) {
  uint64_t sum=0; const auto begin=Clock::now();
  for(uint32_t nonce:nonces) sum^=consume_digest(openssl_hash(nonce));
  const auto end=Clock::now(); checksum^=sum;
  return std::chrono::duration<double>(end-begin).count();
}
static double median3_local(std::array<double,3> v) { std::sort(v.begin(),v.end()); return v[1]; }
int main(int argc,char** argv) {
  const uint64_t max_bytes=argc>1?std::stoull(argv[1]):(128ull<<20);
  const uint64_t sizes[]={1ull<<20,16ull<<20,64ull<<20,128ull<<20};
  const uint8_t expected[32]={0x6f,0xe2,0x8c,0x0a,0xb6,0xf1,0xb3,0x72,0xc1,0xa6,0xa2,0x46,0xae,0x63,0xf7,0x4f,0x93,0x1e,0x83,0x65,0xe1,0x5a,0x08,0x9c,0x68,0xd6,0x19,0x00,0x00,0x00,0x00,0x00};
  const auto genesis=openssl_hash(2083236893u);
  if(!std::equal(genesis.begin(),genesis.end(),expected)) { std::cerr<<"GENESIS_VECTOR=FAIL\n"; return 1; }
  uint64_t checksum=0;
  std::cout<<"cache_test=MatrixFlow_bitplane_SHA256d_vs_OpenSSL\nmatrixflow_variant=ripple_csa_midstate\nnonce_input_bytes_per_hash=4\nrepetitions=3_median\n";
  for(uint64_t bytes:sizes) {
    if(bytes>max_bytes) continue;
    const uint64_t count=bytes/sizeof(uint32_t);
    if(count%64) return 2;
    std::vector<uint32_t> nonces(static_cast<size_t>(count));
    for(uint64_t i=0;i<count;i++) nonces[static_cast<size_t>(i)]=static_cast<uint32_t>(i);
    std::cout<<"working_set_bytes="<<bytes<<"\nworking_set_mib="<<double(bytes)/(1024.0*1024.0)<<"\nhashes="<<count<<"\n";
    add_mode=0; use_csa=true;
    for(size_t i=0;i<nonces.size();i+=64) {
      const auto batch=bitplane_batch(nonces.data()+i,true);
      for(size_t lane=0;lane<64;lane++) if(batch[lane]!=openssl_hash(nonces[i+lane])) {
        std::cerr<<"EXACTNESS_FAIL nonce="<<nonces[i+lane]<<"\n"; return 1;
      }
    }
    std::array<double,3> mf{},ossl{};
    for(int r=0;r<3;r++) { mf[r]=run_matrixflow(nonces,checksum); ossl[r]=run_openssl(nonces,checksum); }
    const double m=median3_local(mf), o=median3_local(ossl);
    std::cout<<std::fixed<<std::setprecision(6)
      <<"matrixflow_seconds="<<m<<"\nmatrixflow_hashes_per_second="<<count/m
      <<"\nopenssl_seconds="<<o<<"\nopenssl_hashes_per_second="<<count/o
      <<"\nmatrixflow_over_openssl="<<o/m<<"x\nexact_all_nonces=PASS\n";
  }
  std::cout<<"known_genesis_vector=PASS\nchecksum="<<checksum<<"\nCACHE_RESIDENT_SHA256D_PASS\n";
  return 0;
}
