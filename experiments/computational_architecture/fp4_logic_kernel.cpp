// MatrixFlow FP4 logic kernel: two 4-bit symbols per byte.
// FP4 here means a 16-state logical alphabet (0..15), NOT IEEE floating point.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using Bytes=std::vector<uint8_t>;
using Clock=std::chrono::steady_clock;

static inline uint8_t gf16_mul(uint8_t a,uint8_t b) {
    uint8_t out=0;
    for(int i=0;i<4;++i) {
        if(b&1) out^=a;
        b>>=1;
        a<<=1;
        if(a&0x10) a^=0x13; // x^4 + x + 1
    }
    return out&0x0f;
}
static inline uint8_t nonlinear(uint8_t x) {
    // Reversible 4-bit permutation: multiplicative inverse in GF(16),
    // with zero mapped to zero, followed by an affine XOR.
    uint8_t inv=0;
    if(x) for(uint8_t y=1;y<16;++y) if(gf16_mul(x,y)==1) { inv=y; break; }
    return static_cast<uint8_t>((((inv<<1)|(inv>>3)) ^ 0x09)&0x0f);
}
static inline uint8_t get4(const Bytes& p,std::size_t i) {
    const uint8_t v=p[i>>1];
    return (i&1)?(v>>4):(v&0x0f);
}
static inline void set4(Bytes& p,std::size_t i,uint8_t v) {
    uint8_t& d=p[i>>1]; v&=0x0f;
    if(i&1) d=static_cast<uint8_t>((d&0x0f)|(v<<4));
    else d=static_cast<uint8_t>((d&0xf0)|v);
}
static Bytes pack(const Bytes& u) {
    Bytes p((u.size()+1)/2,0);
    for(std::size_t i=0;i<u.size();++i) set4(p,i,u[i]);
    return p;
}
static Bytes unpack(const Bytes& p,std::size_t n) {
    Bytes u(n);
    for(std::size_t i=0;i<n;++i) u[i]=get4(p,i);
    return u;
}
enum Op { XOR_OP, AND_OP, ADD_Z16, MUL_GF16, SBOX };
static uint8_t apply(Op op,uint8_t a,uint8_t b) {
    switch(op) {
      case XOR_OP: return a^b;
      case AND_OP: return a&b;
      case ADD_Z16: return static_cast<uint8_t>((a+b)&15);
      case MUL_GF16: return gf16_mul(a,b);
      case SBOX: return nonlinear(a);
    }
    return 0;
}
static Bytes byte_kernel(const Bytes& a,const Bytes& b,Op op) {
    Bytes out(a.size());
    for(std::size_t i=0;i<a.size();++i) out[i]=apply(op,a[i],b.empty()?0:b[i]);
    return out;
}
static const uint8_t (&gf_table())[16][16] {
    static uint8_t table[16][16];
    static bool ready=false;
    if(!ready) { for(uint8_t x=0;x<16;++x) for(uint8_t y=0;y<16;++y) table[x][y]=gf16_mul(x,y); ready=true; }
    return table;
}
static const uint8_t (&sbox_table())[16] {
    static uint8_t table[16];
    static bool ready=false;
    if(!ready) { for(uint8_t x=0;x<16;++x) table[x]=nonlinear(x); ready=true; }
    return table;
}
static Bytes packed_kernel(const Bytes& a,const Bytes& b,std::size_t n,Op op) {
    Bytes out((n+1)/2,0);
    const std::size_t bytes=out.size();
    // Two independent 4-bit lanes per byte; never allow a carry across lanes.
    if(op==XOR_OP || op==AND_OP) {
        for(std::size_t i=0;i<bytes;++i) out[i]=(op==XOR_OP)?static_cast<uint8_t>(a[i]^b[i]):static_cast<uint8_t>(a[i]&b[i]);
        return out;
    }
    if(op==ADD_Z16) {
        for(std::size_t i=0;i<bytes;++i) {
            const uint8_t lo=static_cast<uint8_t>((a[i]&15)+(b[i]&15));
            const uint8_t hi=static_cast<uint8_t>((a[i]>>4)+(b[i]>>4));
            out[i]=static_cast<uint8_t>((lo&15)|((hi&15)<<4));
        }
        return out;
    }
    if(op==MUL_GF16) {
        const auto& table=gf_table();
        for(std::size_t i=0;i<n;++i) set4(out,i,table[get4(a,i)][get4(b,i)]);
        return out;
    }
    const auto& table=sbox_table();
    for(std::size_t i=0;i<n;++i) set4(out,i,table[get4(a,i)]);
    return out;
}
static double median(std::vector<double> v) {
    std::sort(v.begin(),v.end()); return v[v.size()/2];
}
template<class Fn> static double bench(Fn fn,int reps) {
    fn(); std::vector<double> t;
    for(int r=0;r<reps;++r) {
        auto a=Clock::now(); fn(); auto b=Clock::now();
        t.push_back(std::chrono::duration<double,std::milli>(b-a).count());
    }
    return median(t);
}
static bool equal(const Bytes& a,const Bytes& b) { return a==b; }

int main(int argc,char** argv) {
    std::size_t n=1u<<20; int reps=7; bool smoke=false;
    for(int i=1;i<argc;++i) {
        std::string s=argv[i];
        if(s=="--smoke") smoke=true;
        else if(s=="--nodes" && i+1<argc) n=static_cast<std::size_t>(std::strtoull(argv[++i],nullptr,10));
        else if(s=="--repeats" && i+1<argc) reps=std::atoi(argv[++i]);
    }
    if(smoke) { n=4096; reps=3; }
    if(!n || reps<=0) return 2;
    // Exhaustive 16-state algebra checks: XOR/AND/Z16/GF16 and S-box range.
    bool seen[16]={false};
    for(uint8_t x=0;x<16;++x) {
        if(gf16_mul(x,0)!=0 || gf16_mul(x,1)!=x) return 4;
        const uint8_t sx=nonlinear(x);
        if(sx>15 || seen[sx]) return 5;
        seen[sx]=true;
        for(uint8_t y=0;y<16;++y) {
            if(apply(XOR_OP,x,y)>15 || apply(AND_OP,x,y)>15 ||
               apply(ADD_Z16,x,y)>15 || apply(MUL_GF16,x,y)>15) return 6;
            if(apply(XOR_OP,x,y)!=(x^y)) return 7;
            if(apply(ADD_Z16,x,y)!=((x+y)&15)) return 8;
        }
    }
    Bytes a(n),b(n);
    uint32_t seed=0x4d465034u;
    for(std::size_t i=0;i<n;++i) {
        seed=seed*1664525u+1013904223u; a[i]=static_cast<uint8_t>((seed>>24)&15);
        seed=seed*1664525u+1013904223u; b[i]=static_cast<uint8_t>((seed>>24)&15);
    }
    const Bytes pa=pack(a),pb=pack(b);
    const char* names[]={"xor","and","z16_add","gf16_multiply","gf16_inverse_affine_sbox"};
    const Op ops[]={XOR_OP,AND_OP,ADD_Z16,MUL_GF16,SBOX};
    std::cout<<std::fixed<<std::setprecision(6);
    std::cout<<"{\"nodes\":"<<n<<",\"packed_bytes\":"<<pa.size()
             <<",\"unpacked_bytes\":"<<a.size()<<",\"bits_per_node\":4,\"results\":[";
    for(int k=0;k<5;++k) {
        const Bytes ref=byte_kernel(a,b,ops[k]);
        const Bytes got=unpack(packed_kernel(pa,pb,n,ops[k]),n);
        if(!equal(ref,got)) { std::cerr<<"packed/unpacked mismatch: "<<names[k]<<"\n"; return 3; }
        const double byte_ms=bench([&](){ volatile auto out=byte_kernel(a,b,ops[k]); (void)out; },reps);
        const double packed_ms=bench([&](){ volatile auto out=packed_kernel(pa,pb,n,ops[k]); (void)out; },reps);
        if(k) std::cout<<",";
        std::cout<<"{\"op\":\""<<names[k]<<"\",\"exact_match\":true"
                 <<",\"byte_ms\":"<<byte_ms<<",\"packed_ms\":"<<packed_ms
                 <<",\"observed_speedup\":"<<(byte_ms/packed_ms)
                 <<",\"storage_reduction\":2.0}";
    }
    std::cout<<"]}\n";
}
