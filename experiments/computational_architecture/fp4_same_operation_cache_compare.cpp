// MatrixFlow Pass35: same Boolean transform across byte, AVX2 and bit-sliced layouts.
// The four-bit symbols are logical nibbles, not IEEE FP4 floating point.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  #include <intrin.h>
  #include <immintrin.h>
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
#elif defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
  #include <cpuid.h>
  #include <immintrin.h>
#endif

#if defined(__AVX2__) || defined(_M_AVX2)
  #define MF35_AVX2_COMPILED 1
#else
  #define MF35_AVX2_COMPILED 0
#endif

using Clock35 = std::chrono::steady_clock;
static volatile uint64_t sink35 = 0;

struct CpuInfo35 {
    unsigned logical = 0, l1_kb = 0, l2_kb = 0, l3_kb = 0;
    bool avx2 = false;
    std::string cache_source = "unavailable";
};

static void cpuid35(unsigned leaf, unsigned subleaf, int out[4]) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int r[4] = {};
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(subleaf));
    for (int i=0;i<4;++i) out[i]=r[i];
#elif defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    unsigned a=0,b=0,c=0,d=0;
    __cpuid_count(leaf,subleaf,a,b,c,d);
    out[0]=static_cast<int>(a); out[1]=static_cast<int>(b);
    out[2]=static_cast<int>(c); out[3]=static_cast<int>(d);
#else
    (void)leaf; (void)subleaf; std::fill(out,out+4,0);
#endif
}

static uint64_t xgetbv35() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    return _xgetbv(0);
#elif defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    unsigned a=0,d=0;
    __asm__ volatile("xgetbv" : "=a"(a), "=d"(d) : "c"(0));
    return (static_cast<uint64_t>(d)<<32)|a;
#else
    return 0;
#endif
}

static bool has_avx2_35() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int r[4]={}; cpuid35(1,0,r);
    const bool osx=(r[2]&(1<<27))!=0, avx=(r[2]&(1<<28))!=0;
    if(!osx || !avx || (xgetbv35()&0x6)!=0x6) return false;
    cpuid35(7,0,r); return (r[1]&(1<<5))!=0;
#elif defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    __builtin_cpu_init(); return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

static CpuInfo35 detect_cpu35() {
    CpuInfo35 info;
    int r[4]={}; cpuid35(1,0,r);
    info.logical=(static_cast<unsigned>(r[1])>>16)&255u;
    if(info.logical==0) info.logical=std::thread::hardware_concurrency();
    info.avx2=has_avx2_35();
    cpuid35(0,0,r);
    if(static_cast<unsigned>(r[0])>=4) {
        for(unsigned i=0;i<16;++i) {
            cpuid35(4,i,r);
            const unsigned type=static_cast<unsigned>(r[0])&31u;
            if(type==0) break;
            const unsigned level=(static_cast<unsigned>(r[0])>>5)&7u;
            const uint64_t line=(static_cast<unsigned>(r[1])&0xfffu)+1u;
            const uint64_t partitions=((static_cast<unsigned>(r[1])>>12)&0x3ffu)+1u;
            const uint64_t ways=((static_cast<unsigned>(r[1])>>22)&0x3ffu)+1u;
            const uint64_t sets=static_cast<unsigned>(r[2])+1ull;
            const unsigned kb=static_cast<unsigned>((line*partitions*ways*sets)/1024ull);
            if(level==1 && type==1) info.l1_kb=kb;
            if(level==2) info.l2_kb=kb;
            if(level==3) info.l3_kb=kb;
        }
    }
    if(info.l1_kb||info.l2_kb||info.l3_kb) info.cache_source="CPUID";
#if defined(_WIN32)
    DWORD bytes=0;
    GetLogicalProcessorInformationEx(RelationCache,nullptr,&bytes);
    if(GetLastError()==ERROR_INSUFFICIENT_BUFFER && bytes>0) {
        std::vector<unsigned char> buf(bytes);
        auto* item=reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data());
        if(GetLogicalProcessorInformationEx(RelationCache,item,&bytes)) {
            DWORD off=0;
            while(off<bytes) {
                item=reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()+off);
                if(item->Relationship==RelationCache) {
                    const unsigned level=item->Cache.Level, kb=item->Cache.CacheSize/1024u;
                    if(level==1 && (item->Cache.Type==CacheData||item->Cache.Type==CacheUnified)) info.l1_kb=std::max(info.l1_kb,kb);
                    if(level==2) info.l2_kb=std::max(info.l2_kb,kb);
                    if(level==3) info.l3_kb=std::max(info.l3_kb,kb);
                }
                if(item->Size==0) break;
                off+=item->Size;
            }
            if(info.l1_kb||info.l2_kb||info.l3_kb) info.cache_source="Windows API";
        }
    }
#elif defined(__linux__)
    auto parse_kb=[](const std::string& s)->unsigned {
        if(s.empty()) return 0;
        unsigned long n=0;
        for(char c:s) {
            if(c>='0'&&c<='9') n=n*10+static_cast<unsigned>(c-'0');
            else if(c=='M'||c=='m') n*=1024ul;
        }
        return static_cast<unsigned>(n);
    };
    for(unsigned i=0;i<32;++i) {
        const std::string base="/sys/devices/system/cpu/cpu0/cache/index"+std::to_string(i)+"/";
        std::ifstream lf(base+"level"), tf(base+"type"), sf(base+"size");
        unsigned level=0; std::string type,size;
        if(!(lf>>level)||!(tf>>type)||!(sf>>size)) continue;
        const unsigned kb=parse_kb(size);
        if(level==1&&(type=="Data"||type=="Unified")) info.l1_kb=std::max(info.l1_kb,kb);
        if(level==2) info.l2_kb=std::max(info.l2_kb,kb);
        if(level==3) info.l3_kb=std::max(info.l3_kb,kb);
    }
    if(info.l1_kb||info.l2_kb||info.l3_kb) info.cache_source="Linux sysfs";
#endif
    return info;
}

// Identical four-bit Boolean transform in every representation.
static inline uint8_t transform35(uint8_t v) {
    const uint8_t a=v&1u, b=(v>>1)&1u, c=(v>>2)&1u, d=(v>>3)&1u;
    const uint8_t q0=a^b^d;
    const uint8_t q1=b^c^(a&d);
    const uint8_t q2=c^d^(a&b);
    const uint8_t q3=d^a^(b&c);
    return static_cast<uint8_t>(q0|(q1<<1)|(q2<<2)|(q3<<3));
}

static void run_scalar35(std::vector<uint8_t>& v, unsigned rounds) {
    for(unsigned r=0;r<rounds;++r) {
#if defined(_MSC_VER)
        // Keep the reference genuinely scalar under MSVC; the SIMD path is explicit below.
        #pragma loop(no_vector)
#endif
        for(size_t i=0;i<v.size();++i) v[i]=transform35(v[i]);
    }
}

#if MF35_AVX2_COMPILED
static void run_avx2_35(std::vector<uint8_t>& v, unsigned rounds) {
    const __m256i one=_mm256_set1_epi8(1);
    for(unsigned r=0;r<rounds;++r) {
        size_t i=0;
        for(;i+32<=v.size();i+=32) {
            const __m256i x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(v.data()+i));
            const __m256i a=_mm256_and_si256(x,one);
            const __m256i b=_mm256_and_si256(_mm256_srli_epi16(x,1),one);
            const __m256i c=_mm256_and_si256(_mm256_srli_epi16(x,2),one);
            const __m256i d=_mm256_and_si256(_mm256_srli_epi16(x,3),one);
            const __m256i q0=_mm256_xor_si256(_mm256_xor_si256(a,b),d);
            const __m256i q1=_mm256_xor_si256(_mm256_xor_si256(b,c),_mm256_and_si256(a,d));
            const __m256i q2=_mm256_xor_si256(_mm256_xor_si256(c,d),_mm256_and_si256(a,b));
            const __m256i q3=_mm256_xor_si256(_mm256_xor_si256(d,a),_mm256_and_si256(b,c));
            __m256i out=_mm256_or_si256(q0,_mm256_slli_epi16(q1,1));
            out=_mm256_or_si256(out,_mm256_slli_epi16(q2,2));
            out=_mm256_or_si256(out,_mm256_slli_epi16(q3,3));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(v.data()+i),out);
        }
        for(;i<v.size();++i) v[i]=transform35(v[i]);
    }
}
#endif

struct Planes35 {
    std::array<std::vector<uint64_t>,4> p;
    explicit Planes35(size_t nodes) {
        const size_t words=(nodes+63)/64;
        for(auto& x:p) x.assign(words,0);
    }
};
static void encode35(const std::vector<uint8_t>& src, Planes35& dst) {
    for(auto& plane:dst.p) std::fill(plane.begin(),plane.end(),0);
    for(size_t i=0;i<src.size();++i) {
        const uint64_t mask=uint64_t(1)<<(i&63);
        const size_t word=i>>6;
        for(unsigned bit=0;bit<4;++bit) if((src[i]>>bit)&1u) dst.p[bit][word]|=mask;
    }
}
static void decode35(const Planes35& src, std::vector<uint8_t>& dst) {
    for(size_t i=0;i<dst.size();++i) {
        const size_t word=i>>6; const uint64_t mask=uint64_t(1)<<(i&63);
        uint8_t value=0;
        for(unsigned bit=0;bit<4;++bit) if(src.p[bit][word]&mask) value|=static_cast<uint8_t>(1u<<bit);
        dst[i]=value;
    }
}
static void run_bitsliced35(Planes35& x, unsigned rounds) {
    const size_t words=x.p[0].size();
    for(unsigned r=0;r<rounds;++r) for(size_t i=0;i<words;++i) {
        const uint64_t a=x.p[0][i],b=x.p[1][i],c=x.p[2][i],d=x.p[3][i];
        x.p[0][i]=a^b^d;
        x.p[1][i]=b^c^(a&d);
        x.p[2][i]=c^d^(a&b);
        x.p[3][i]=d^a^(b&c);
    }
}
static uint64_t checksum35(const std::vector<uint8_t>& v) {
    uint64_t h=1469598103934665603ull;
    for(uint8_t x:v) { h^=x; h*=1099511628211ull; }
    return h;
}
static double median35(std::vector<double> x) {
    std::sort(x.begin(),x.end()); return x[x.size()/2];
}

struct Result35 {
    double scalar=0,avx2=0,bits_kernel=0,bits_e2e=0;
    uint64_t checksum=0;
};
static Result35 benchmark_size35(size_t nodes,unsigned rounds,unsigned repeats) {
    std::vector<uint8_t> initial(nodes),expected(nodes),state(nodes),decoded(nodes);
    uint32_t seed=0x4d463335u ^ static_cast<uint32_t>(nodes);
    for(size_t i=0;i<nodes;++i) { seed=seed*1664525u+1013904223u; initial[i]=static_cast<uint8_t>((seed>>28)&15u); }
    expected=initial; run_scalar35(expected,rounds);
    const uint64_t expected_hash=checksum35(expected);
    Planes35 planes(nodes);
    std::vector<double> ts,ta,tb,te;
    ts.reserve(repeats); ta.reserve(repeats); tb.reserve(repeats); te.reserve(repeats);
    uint64_t combined=0;

    auto sample_scalar=[&](){
        state=initial; auto a=Clock35::now(); run_scalar35(state,rounds); auto b=Clock35::now();
        if(state!=expected) throw std::runtime_error("scalar output mismatch");
        combined=(combined*1099511628211ull)^checksum35(state);
        return std::chrono::duration<double,std::milli>(b-a).count();
    };
    auto sample_avx2=[&](){
        state=initial; auto a=Clock35::now();
#if MF35_AVX2_COMPILED
        run_avx2_35(state,rounds);
#else
        run_scalar35(state,rounds);
#endif
        auto b=Clock35::now();
        if(state!=expected) throw std::runtime_error("AVX2 output mismatch");
        combined=(combined*1099511628211ull)^checksum35(state);
        return std::chrono::duration<double,std::milli>(b-a).count();
    };
    auto sample_bits_kernel=[&](){
        encode35(initial,planes);
        auto a=Clock35::now(); run_bitsliced35(planes,rounds); auto b=Clock35::now();
        decode35(planes,decoded);
        if(decoded!=expected) throw std::runtime_error("bit-sliced output mismatch");
        combined=(combined*1099511628211ull)^checksum35(decoded);
        return std::chrono::duration<double,std::milli>(b-a).count();
    };
    auto sample_bits_e2e=[&](){
        auto a=Clock35::now(); encode35(initial,planes); run_bitsliced35(planes,rounds); decode35(planes,decoded); auto b=Clock35::now();
        if(decoded!=expected) throw std::runtime_error("bit-sliced end-to-end output mismatch");
        combined=(combined*1099511628211ull)^checksum35(decoded);
        return std::chrono::duration<double,std::milli>(b-a).count();
    };

    (void)sample_scalar(); (void)sample_avx2(); (void)sample_bits_kernel(); (void)sample_bits_e2e();
    for(unsigned r=0;r<repeats;++r) {
        const unsigned order=r&3u;
        for(unsigned k=0;k<4;++k) {
            const unsigned which=(order+k)&3u;
            double ms=0;
            if(which==0) ms=sample_scalar();
            else if(which==1) ms=sample_avx2();
            else if(which==2) ms=sample_bits_kernel();
            else ms=sample_bits_e2e();
            if(which==0) ts.push_back(ms);
            else if(which==1) ta.push_back(ms);
            else if(which==2) tb.push_back(ms);
            else te.push_back(ms);
        }
    }
    if(combined==0 || expected_hash==0) throw std::runtime_error("unexpected empty checksum");
    sink35^=combined;
    Result35 out;
    out.scalar=median35(ts); out.avx2=median35(ta);
    out.bits_kernel=median35(tb); out.bits_e2e=median35(te);
    out.checksum=expected_hash;
    return out;
}

#ifndef MATRIXFLOW_PASS35_LIBRARY_ONLY
int main(int argc,char** argv) {
    unsigned rounds=4,repeats=5; bool smoke=false;
    for(int i=1;i<argc;++i) {
        const std::string arg=argv[i];
        if(arg=="--rounds"&&i+1<argc) rounds=static_cast<unsigned>(std::strtoul(argv[++i],nullptr,10));
        else if(arg=="--repeats"&&i+1<argc) repeats=static_cast<unsigned>(std::strtoul(argv[++i],nullptr,10));
        else if(arg=="--smoke") smoke=true;
    }
    if(rounds==0||repeats<3||repeats>101) return 2;
    const CpuInfo35 cpu=detect_cpu35();
    std::cout<<"MATRIXFLOW_PASS35_CPU_INFO logical_processors="<<cpu.logical
             <<" avx2_supported="<<(cpu.avx2?"true":"false")
             <<" avx2_kernel_compiled="<<(MF35_AVX2_COMPILED?"true":"false")
             <<" cache_source="<<cpu.cache_source
             <<" l1_data_kb="<<cpu.l1_kb<<" l2_kb="<<cpu.l2_kb
             <<" l3_kb="<<cpu.l3_kb<<"\n";
    if(MF35_AVX2_COMPILED && !cpu.avx2) { std::cerr<<"AVX2 kernel compiled but CPU/OS does not support AVX2\n"; return 4; }
    if(!MF35_AVX2_COMPILED) { std::cerr<<"Build with AVX2 enabled to run the three-way comparison\n"; return 5; }

    const std::array<size_t,9> production_sizes={16*1024,32*1024,64*1024,256*1024,1024*1024,4*1024*1024,16*1024*1024,64*1024*1024,128*1024*1024};
    const std::array<size_t,9> smoke_sizes={1024,2048,4096,8192,16384,32768,65536,131072,262144};
    std::cout<<"MATRIXFLOW_PASS35 columns=byte_payload_bytes,bitplane_payload_bytes,nodes,rounds,repeats,scalar_byte_ms,avx2_byte_ms,bitsliced_kernel_ms,bitsliced_e2e_ms,scalar_over_avx2,avx2_over_bitsliced_kernel,avx2_over_bitsliced_e2e,checksum\n";
    const auto* selected_sizes = smoke ? &smoke_sizes : &production_sizes;
    for(size_t size_index=0; size_index<selected_sizes->size(); ++size_index) {
        const size_t bytes=(*selected_sizes)[size_index];
        const size_t nodes=bytes;
        const size_t bitplane_bytes=((nodes+63)/64)*4*sizeof(uint64_t);
        try {
            const Result35 r=benchmark_size35(nodes,rounds,repeats);
            std::cout<<bytes<<","<<bitplane_bytes<<","<<nodes<<","<<rounds<<","<<repeats<<","
                     <<std::fixed<<std::setprecision(6)<<r.scalar<<","<<r.avx2<<","<<r.bits_kernel<<","<<r.bits_e2e<<","
                     <<std::setprecision(3)<<r.scalar/r.avx2<<","<<r.avx2/r.bits_kernel<<","<<r.avx2/r.bits_e2e<<","
                     <<r.checksum<<"\n";
        } catch(const std::exception& e) {
            std::cerr<<"Pass35 failure at "<<nodes<<" nodes: "<<e.what()<<"\n"; return 3;
        }
    }
    return sink35==0xdeadbeefull ? 1 : 0;
}
#endif // MATRIXFLOW_PASS35_LIBRARY_ONLY
