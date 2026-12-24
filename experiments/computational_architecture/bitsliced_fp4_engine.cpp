// MatrixFlow bit-sliced 4-bit logic engine.
// 64 FP4 symbols are represented by four uint64_t bit planes.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using U64=uint64_t;
using P4=std::array<U64,4>;
using Clock=std::chrono::steady_clock;

static inline P4 bxor(const P4&a,const P4&b){ return {a[0]^b[0],a[1]^b[1],a[2]^b[2],a[3]^b[3]}; }
static inline P4 band(const P4&a,const P4&b){ return {a[0]&b[0],a[1]&b[1],a[2]&b[2],a[3]&b[3]}; }
static inline P4 add_z16(const P4&a,const P4&b){
    P4 s{}; U64 c=a[0]&b[0]; s[0]=a[0]^b[0];
    for(int i=1;i<4;++i){ U64 p=a[i]^b[i]; s[i]=p^c; c=(a[i]&b[i])|(p&c); }
    return s;
}
static inline P4 gf16_mul(const P4&a,const P4&b){
    U64 p[7]={};
    for(int i=0;i<4;++i) for(int j=0;j<4;++j) p[i+j]^=(a[i]&b[j]);
    // Reduce modulo x^4+x+1 (binary polynomial 0x13).
    for(int k=6;k>=4;--k){ U64 v=p[k]; p[k-4]^=v; p[k-3]^=v; }
    return {p[0],p[1],p[2],p[3]};
}
static inline P4 sbox(const P4&x){
    // Inverse x^14 in GF(16), zero remains zero; then rotate-left-1 XOR 0x9.
    P4 x2=gf16_mul(x,x), x4=gf16_mul(x2,x2), x8=gf16_mul(x4,x4);
    P4 inv=gf16_mul(gf16_mul(x2,x4),x8);
    return {~inv[3],inv[0],inv[1],~inv[2]};
}
static inline P4 apply(const P4&a,const P4&b,int op){
    if(op==0) return bxor(a,b);
    if(op==1) return band(a,b);
    if(op==2) return add_z16(a,b);
    if(op==3) return gf16_mul(a,b);
    return sbox(a);
}
static inline uint8_t gf_scalar(uint8_t a,uint8_t b){
    uint8_t out=0;
    for(int i=0;i<4;++i){ if(b&1) out^=a; b>>=1; a<<=1; if(a&16) a^=0x13; }
    return out&15;
}
static inline uint8_t sbox_scalar(uint8_t x){
    uint8_t inv=0;
    if(x) for(uint8_t y=1;y<16;++y) if(gf_scalar(x,y)==1){inv=y;break;}
    return static_cast<uint8_t>((((inv<<1)|(inv>>3))^9)&15);
}
static inline uint8_t scalar(uint8_t a,uint8_t b,int op){
    switch(op){case 0:return a^b;case 1:return a&b;case 2:return (a+b)&15;case 3:return gf_scalar(a,b);default:return sbox_scalar(a);}
}
static std::vector<P4> encode(const std::vector<uint8_t>&v){
    std::vector<P4> out((v.size()+63)/64);
    for(std::size_t i=0;i<v.size();++i) for(int bit=0;bit<4;++bit) if(v[i]&(1u<<bit)) out[i/64][bit]|=(U64(1)<<(i%64));
    return out;
}
static std::vector<uint8_t> decode(const std::vector<P4>&v,std::size_t n){
    std::vector<uint8_t> out(n);
    for(std::size_t i=0;i<n;++i) for(int bit=0;bit<4;++bit) out[i]|=static_cast<uint8_t>(((v[i/64][bit]>>(i%64))&1u)<<bit);
    return out;
}
static std::vector<uint8_t> byte_run(const std::vector<uint8_t>&a,const std::vector<uint8_t>&b,int op){
    std::vector<uint8_t> out(a.size());
    for(std::size_t i=0;i<a.size();++i) out[i]=scalar(a[i],b.empty()?0:b[i],op);
    return out;
}
static std::vector<P4> bitslice_run(const std::vector<P4>&a,const std::vector<P4>&b,int op){
    std::vector<P4> out(a.size());
    for(std::size_t i=0;i<a.size();++i) out[i]=apply(a[i],b.empty()?P4{}:b[i],op);
    return out;
}
static double median(std::vector<double>v){std::sort(v.begin(),v.end());return v[v.size()/2];}
template<class F> static double bench(F f,int reps){f();std::vector<double>t;for(int i=0;i<reps;++i){auto a=Clock::now();f();auto b=Clock::now();t.push_back(std::chrono::duration<double,std::milli>(b-a).count());}return median(t);}
int main(int argc,char**argv){
    std::size_t n=1u<<20;int reps=7;bool smoke=false;
    for(int i=1;i<argc;++i){std::string s=argv[i];if(s=="--smoke")smoke=true;else if(s=="--nodes"&&i+1<argc)n=std::strtoull(argv[++i],nullptr,10);else if(s=="--repeats"&&i+1<argc)reps=std::atoi(argv[++i]);}
    if(smoke){n=4099;reps=3;} if(!n||reps<1)return 2;
    std::vector<uint8_t>a(n),b(n);uint32_t seed=0x4d463634u;
    for(std::size_t i=0;i<n;++i){seed=seed*1664525u+1013904223u;a[i]=(seed>>24)&15;seed=seed*1664525u+1013904223u;b[i]=(seed>>24)&15;}
    auto pa=encode(a),pb=encode(b);const char*names[]={"xor","and","z16_add","gf16_multiply","gf16_inverse_affine_sbox"};
    std::cout<<std::fixed<<std::setprecision(6)<<"{\"nodes\":"<<n<<",\"blocks\":"<<pa.size()<<",\"bitplane_bytes\":"<<pa.size()*sizeof(P4)<<",\"byte_reference_bytes\":"<<n<<",\"results\":[";
    for(int op=0;op<5;++op){
        auto ref=byte_run(a,b,op);auto got=decode(bitslice_run(pa,pb,op),n);
        if(ref!=got){std::cerr<<"mismatch "<<names[op]<<"\n";return 3;}
        double bt=bench([&](){volatile auto q=byte_run(a,b,op);(void)q;},reps);
        double st=bench([&](){volatile auto q=bitslice_run(pa,pb,op);(void)q;},reps);
        if(op)std::cout<<",";
        std::cout<<"{\"op\":\""<<names[op]<<"\",\"exact_match\":true,\"byte_ms\":"<<bt<<",\"bitsliced_ms\":"<<st<<",\"speedup\":"<<bt/st<<"}";
    }
    std::cout<<"]}\n";
}
