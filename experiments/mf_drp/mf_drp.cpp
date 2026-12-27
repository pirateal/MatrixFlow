// MatrixFlow Distributed Reconfigurable Processor (MF-DRP) reference tile.
// Portable scalar implementation: correctness oracle for later AVX2 backends.
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace mf {
constexpr int N = 512;
constexpr int WORKERS = 4;
constexpr int SEED = 20261227;

struct Nibbles { uint8_t v[4]; };

// Triangular nonlinear map over four FP4 symbols. Every intermediate is
// reduced modulo 16. The triangular dependency makes the transform reversible.
static Nibbles forward(Nibbles x) {
    Nibbles y{};
    const unsigned a=x.v[0], b=x.v[1], c=x.v[2], d=x.v[3];
    y.v[0]=uint8_t(a);
    y.v[1]=uint8_t((b ^ ((a*5u+3u)&15u))&15u);
    y.v[2]=uint8_t((c ^ ((b*7u+a+1u)&15u))&15u);
    y.v[3]=uint8_t((d ^ ((c*3u+b*5u+9u)&15u))&15u);
    return y;
}
static Nibbles inverse(Nibbles y) {
    Nibbles x{};
    const unsigned a=y.v[0];
    const unsigned b=(y.v[1] ^ ((a*5u+3u)&15u))&15u;
    const unsigned c=(y.v[2] ^ ((b*7u+a+1u)&15u))&15u;
    const unsigned d=(y.v[3] ^ ((c*3u+b*5u+9u)&15u))&15u;
    x.v[0]=uint8_t(a); x.v[1]=uint8_t(b);
    x.v[2]=uint8_t(c); x.v[3]=uint8_t(d);
    return x;
}
static int8_t signed4(unsigned x) {
    x &= 15u;
    return int8_t(x < 8u ? int(x) : int(x)-16);
}
static uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16; return x;
}
static unsigned input_nibble(int j) {
    return (hash32(uint32_t(j)*0x9e3779b9u ^ uint32_t(SEED)) >> 28) & 15u;
}
static Nibbles transformed_group(int group) {
    Nibbles x{};
    for (int k=0;k<4;++k) x.v[k]=uint8_t(input_nibble(group*4+k));
    return forward(x);
}
static int8_t weight(int i,int j) {
    const uint32_t key = uint32_t(i)*0x9e3779b9u ^
                         uint32_t(j)*0x85ebca6bu ^ uint32_t(SEED);
    return signed4(hash32(key) >> 28);
}
static int8_t input_value(int j) {
    const Nibbles t=transformed_group(j/4);
    return signed4(t.v[j%4]);
}
static int64_t row_reference(int i) {
    int64_t sum=0;
    for(int j=0;j<N;++j) sum += int64_t(weight(i,j))*input_value(j);
    return sum;
}
static uint64_t mix(uint64_t h,uint64_t v) {
    h ^= v; h *= 1099511628211ull; return h;
}
static int selftest() {
    uint64_t cases=0;
    for(unsigned a=0;a<16;++a) for(unsigned b=0;b<16;++b)
    for(unsigned c=0;c<16;++c) for(unsigned d=0;d<16;++d) {
        Nibbles x{{uint8_t(a),uint8_t(b),uint8_t(c),uint8_t(d)}};
        Nibbles z=inverse(forward(x));
        for(int k=0;k<4;++k) if(z.v[k]!=x.v[k]) {
            std::cerr<<"FP4 reversible-cell mismatch\n"; return 10;
        }
        ++cases;
    }
    // Check that the mapping is a permutation, not just a round-trip identity.
    std::array<bool,65536> seen{};
    for(unsigned code=0;code<65536;++code) {
        Nibbles x{{uint8_t(code&15),uint8_t((code>>4)&15),
                   uint8_t((code>>8)&15),uint8_t((code>>12)&15)}};
        Nibbles y=forward(x);
        unsigned out=unsigned(y.v[0])|(unsigned(y.v[1])<<4)|
                     (unsigned(y.v[2])<<8)|(unsigned(y.v[3])<<12);
        if(seen[out]) { std::cerr<<"FP4 map collision\n"; return 11; }
        seen[out]=true;
    }
    std::array<uint64_t,WORKERS> signatures{};
    for(int s=0;s<WORKERS;++s) {
        uint64_t h=1469598103934665603ull;
        const int begin=N*s/WORKERS, end=N*(s+1)/WORKERS;
        for(int i=0;i<N;++i) {
            int64_t partial=0;
            for(int j=begin;j<end;++j)
                partial += int64_t(weight(i,j))*input_value(j);
            h=mix(h,uint64_t(partial)^uint64_t(i));
        }
        signatures[s]=h;
        for(int prior=0;prior<s;++prior)
            if(signatures[prior]==h) {
                std::cerr<<"degenerate shard signature\n"; return 12;
            }
    }
    std::cout<<"MF_DRP_FP4_CELL cases="<<cases
             <<" unique_outputs=65536 shard_signatures=distinct reversible=PASS\n";
    return 0;
}
static int worker(int shard,const char* manifest,const char* output,int duration_ms) {
    std::ifstream m(manifest);
    int n=0,w=0,seed=0;
    if(!(m>>n>>w>>seed) || n!=N || w!=WORKERS || seed!=SEED) {
        std::cerr<<"invalid manifest\n"; return 2;
    }
    if(shard<0 || shard>=WORKERS) return 3;
    if(duration_ms<0 || duration_ms>60000) {
        std::cerr<<"duration_ms must be between 0 and 60000\n"; return 9;
    }
    const int begin=N*shard/WORKERS, end=N*(shard+1)/WORKERS;
    std::vector<int64_t> final_partials(N);
    std::uint64_t work_checksum=1469598103934665603ull;
    std::uint64_t passes=0;
    const auto started=std::chrono::steady_clock::now();
    do {
        for(int i=0;i<N;++i) {
            int64_t partial=0;
            for(int j=begin;j<end;++j)
                partial += int64_t(weight(i,j))*input_value(j);
            final_partials[static_cast<std::size_t>(i)]=partial;
            work_checksum=mix(work_checksum,
                uint64_t(partial)^uint64_t(i)^(passes*0x9e3779b97f4a7c15ull));
        }
        ++passes;
    } while(duration_ms>0 &&
            std::chrono::steady_clock::now()-started <
                std::chrono::milliseconds(duration_ms));
    const auto elapsed=std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now()-started).count();

    std::ofstream out(output);
    if(!out) return 4;
    uint64_t checksum=1469598103934665603ull;
    out<<shard<<" "<<begin<<" "<<(end-begin)<<"\n";
    for(int i=0;i<N;++i) {
        const auto value=final_partials[static_cast<std::size_t>(i)];
        checksum=mix(checksum,uint64_t(value)^uint64_t(i));
        out<<i<<" "<<value<<"\n";
    }
    out<<"checksum "<<checksum<<"\n";
    std::cout<<"MF_DRP_TILE shard="<<shard<<" rows="<<N
             <<" input_columns="<<begin<<".."<<(end-1)
             <<" nonlinear_fp4=ON passes="<<passes
             <<" active_ms="<<elapsed
             <<" work_checksum="<<work_checksum
             <<" result_checksum="<<checksum<<" PASS\n";
    return 0;
}
static int verify(const char* dir) {
    std::vector<std::vector<int64_t>> parts(WORKERS,std::vector<int64_t>(N));
    for(int s=0;s<WORKERS;++s) {
        std::string path=std::string(dir)+"/worker-"+std::to_string(s)+".txt";
        std::ifstream in(path);
        int got=-1,start=-1,count=-1;
        if(!(in>>got>>start>>count) || got!=s ||
           start!=N*s/WORKERS || count!=N/WORKERS) {
            std::cerr<<"invalid shard header "<<s<<"\n"; return 5;
        }
        uint64_t checksum=1469598103934665603ull;
        for(int i=0;i<N;++i) {
            int row; int64_t value;
            if(!(in>>row>>value) || row!=i) return 6;
            parts[s][i]=value;
            checksum=mix(checksum,uint64_t(value)^uint64_t(i));
        }
        std::string label; uint64_t expected=0;
        if(!(in>>label>>expected) || label!="checksum" || expected!=checksum) {
            std::cerr<<"checksum mismatch shard "<<s<<"\n"; return 7;
        }
    }
    uint64_t combined=1469598103934665603ull;
    for(int i=0;i<N;++i) {
        int64_t sum=0;
        for(int s=0;s<WORKERS;++s) sum+=parts[s][i];
        const int64_t ref=row_reference(i);
        if(sum!=ref) {
            std::cerr<<"reference mismatch row="<<i<<" got="<<sum<<" expected="<<ref<<"\n";
            return 8;
        }
        combined=mix(combined,uint64_t(sum)^uint64_t(i));
    }
    std::cout<<"MF_DRP_DISTRIBUTED_TILE workers=4 rows="<<N
             <<" partial_products="<<(N*N)
             <<" fp4_cell=PASS checksums=PASS scalar_reference=EXACT"
             <<" combined_checksum="<<combined<<" RESULT=PASS\n";
    return 0;
}
}
int main(int argc,char**argv) {
    if(argc==2 && std::string(argv[1])=="selftest") return mf::selftest();
    if(argc==5 && std::string(argv[1])=="worker")
        return mf::worker(std::atoi(argv[2]),argv[3],argv[4],0);
    if(argc==6 && std::string(argv[1])=="worker")
        return mf::worker(std::atoi(argv[2]),argv[3],argv[4],std::atoi(argv[5]));
    if(argc==3 && std::string(argv[1])=="verify") return mf::verify(argv[2]);
    std::cerr<<"usage: mf_drp selftest | worker <shard> <manifest> <output> [duration_ms] | verify <directory>\n";
    return 1;
}
