// MatrixFlow Pass34: portable CPU cache and packed-FP4 benchmark.
// Build: cl /O2 /std:c++17 /EHsc fp4_cpu_cache_benchmark.cpp
//    or: g++ -O3 -std=c++17 -march=native fp4_cpu_cache_benchmark.cpp -o fp4_cpu_cache_benchmark
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <fstream>
#include <thread>
#include <sstream>
#include <numeric>
#include <string>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

struct CpuInfo {
    bool avx2 = false;
    unsigned logical = 0;
    unsigned l1_data_kb = 0;
    unsigned l2_kb = 0;
    unsigned l3_kb = 0;
    std::string cache_source = "unavailable";
};

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
static void cpuid(unsigned leaf, unsigned subleaf, int out[4]) {
    int regs[4] = {};
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    for (int i=0;i<4;++i) out[i]=regs[i];
}
static uint64_t xgetbv0() { return _xgetbv(0); }
#elif defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
static void cpuid(unsigned leaf, unsigned subleaf, int out[4]) {
    unsigned a=0,b=0,c=0,d=0;
    __cpuid_count(leaf,subleaf,a,b,c,d);
    out[0]=static_cast<int>(a);out[1]=static_cast<int>(b);
    out[2]=static_cast<int>(c);out[3]=static_cast<int>(d);
}
static uint64_t xgetbv0() {
    unsigned a=0,d=0;
    __asm__ volatile("xgetbv" : "=a"(a), "=d"(d) : "c"(0));
    return (static_cast<uint64_t>(d)<<32)|a;
}
#else
static void cpuid(unsigned, unsigned, int out[4]) { std::fill(out,out+4,0); }
static uint64_t xgetbv0() { return 0; }
#endif

static CpuInfo detect_cpu() {
    CpuInfo info;
    int r[4]={};
    cpuid(1,0,r);
    info.logical=(static_cast<unsigned>(r[1])>>16)&255u;
    const bool osxsave=(r[2]&(1<<27))!=0;
    const bool avx=(r[2]&(1<<28))!=0;
    const bool ymm=osxsave && ((xgetbv0()&0x6)==0x6);
    cpuid(7,0,r);
    info.avx2=avx&&ymm&&((r[1]&(1<<5))!=0);
    cpuid(0,0,r);
    const unsigned maxleaf=static_cast<unsigned>(r[0]);
    if(maxleaf>=4) {
        for(unsigned i=0;i<16;++i) {
            cpuid(4,i,r);
            const unsigned type=static_cast<unsigned>(r[0])&31u;
            if(type==0) break;
            const unsigned level=(static_cast<unsigned>(r[0])>>5)&7u;
            const uint64_t line=(static_cast<unsigned>(r[1])&0xfffu)+1u;
            const uint64_t partitions=((static_cast<unsigned>(r[1])>>12)&0x3ffu)+1u;
            const uint64_t ways=((static_cast<unsigned>(r[1])>>22)&0x3ffu)+1u;
            const uint64_t sets=static_cast<unsigned>(r[2])+1ull;
            const unsigned kb=static_cast<unsigned>((line*partitions*ways*sets)/1024ull);
            if(level==1 && type==1) info.l1_data_kb=kb;
            if(level==2) info.l2_kb=kb;
            if(level==3) info.l3_kb=kb;
        }
    }
    if(info.l1_data_kb||info.l2_kb||info.l3_kb) info.cache_source="CPUID";
#if defined(_WIN32)
    DWORD bytes=0;
    GetLogicalProcessorInformationEx(RelationCache,nullptr,&bytes);
    if(GetLastError()==ERROR_INSUFFICIENT_BUFFER && bytes>0) {
        std::vector<unsigned char> buffer(bytes);
        auto* item=reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data());
        if(GetLogicalProcessorInformationEx(RelationCache,item,&bytes)) {
            DWORD offset=0;
            while(offset<bytes) {
                item=reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()+offset);
                if(item->Relationship==RelationCache) {
                    const unsigned level=item->Cache.Level;
                    const unsigned kb=item->Cache.CacheSize/1024u;
                    if(level==1 && (item->Cache.Type==CacheData||item->Cache.Type==CacheUnified))
                        info.l1_data_kb=std::max(info.l1_data_kb,kb);
                    if(level==2) info.l2_kb=std::max(info.l2_kb,kb);
                    if(level==3) info.l3_kb=std::max(info.l3_kb,kb);
                }
                if(item->Size==0) break;
                offset+=item->Size;
            }
            if(info.l1_data_kb||info.l2_kb||info.l3_kb) info.cache_source="Windows API";
        }
    }
#elif defined(__linux__)
    auto parse_size_kb=[](const std::string& value)->unsigned {
        if(value.empty()) return 0;
        char suffix=0; unsigned long amount=0;
        std::istringstream in(value); in>>amount>>suffix;
        if(suffix=='M'||suffix=='m') amount*=1024ul;
        return static_cast<unsigned>(amount);
    };
    for(unsigned index=0;index<32;++index) {
        const std::string base="/sys/devices/system/cpu/cpu0/cache/index"+std::to_string(index)+"/";
        std::ifstream level_file(base+"level"),type_file(base+"type"),size_file(base+"size");
        unsigned level=0;std::string type,size;
        if(!(level_file>>level)||!(type_file>>type)||!(size_file>>size)) continue;
        const unsigned kb=parse_size_kb(size);
        if(level==1&&(type=="Data"||type=="Unified")) info.l1_data_kb=std::max(info.l1_data_kb,kb);
        if(level==2) info.l2_kb=std::max(info.l2_kb,kb);
        if(level==3) info.l3_kb=std::max(info.l3_kb,kb);
    }
    if(info.l1_data_kb||info.l2_kb||info.l3_kb) info.cache_source="Linux sysfs";
#endif
    if(info.logical==0) info.logical=std::thread::hardware_concurrency();
    return info;
}

using Clock=std::chrono::steady_clock;
static volatile uint64_t sink=0;

static uint64_t run_fp4(uint64_t* p0,uint64_t* p1,uint64_t* p2,uint64_t* p3,size_t words,unsigned rounds) {
    uint64_t acc=0;
    for(unsigned r=0;r<rounds;++r) {
        for(size_t i=0;i<words;++i) {
            // Four-plane nonlinear GF(16)-style mixing proxy:
            // bitwise operations apply to 64 independent four-bit symbols.
            const uint64_t a=p0[i],b=p1[i],c=p2[i],d=p3[i];
            const uint64_t q0=a^b^d;
            const uint64_t q1=b^c^(a&d);
            const uint64_t q2=c^d^(a&b);
            const uint64_t q3=d^a^(b&c);
            p0[i]=q0;p1[i]=q1;p2[i]=q2;p3[i]=q3;
            acc^=q0+(q1<<1)+(q2<<2)+(q3<<3);
        }
    }
    return acc;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(),v.end());
    return v[v.size()/2];
}

int main(int argc,char**argv) {
    unsigned rounds=24,repeats=7;
    for(int i=1;i<argc;++i) {
        const std::string a=argv[i];
        if(a=="--rounds"&&i+1<argc) rounds=static_cast<unsigned>(std::strtoul(argv[++i],nullptr,10));
        else if(a=="--repeats"&&i+1<argc) repeats=static_cast<unsigned>(std::strtoul(argv[++i],nullptr,10));
    }
    if(rounds==0||repeats==0) return 2;
    const CpuInfo cpu=detect_cpu();
    std::cout<<"MATRIXFLOW_PASS34_CPU_INFO"
             <<" logical_processors="<<cpu.logical
             <<" avx2_os_enabled="<<(cpu.avx2?"true":"false")
             <<" cache_source="<<cpu.cache_source
             <<" l1_data_kb="<<cpu.l1_data_kb
             <<" l2_kb="<<cpu.l2_kb
             <<" l3_kb="<<cpu.l3_kb<<"\n";
    std::cout<<"MATRIXFLOW_PASS34 columns=working_set_bytes,fp4_nodes,rounds,median_ms,node_updates_per_sec,checksum\n";
    const std::array<size_t,9> sizes={16*1024,32*1024,64*1024,256*1024,1024*1024,4*1024*1024,16*1024*1024,64*1024*1024,128*1024*1024};
    for(size_t bytes:sizes) {
        const size_t words=std::max<size_t>(1,bytes/(4*sizeof(uint64_t)));
        const size_t actual=words*4*sizeof(uint64_t);
        std::array<std::vector<uint64_t>,4> planes;
        for(unsigned k=0;k<4;++k) {
            planes[k].resize(words);
            uint64_t x=0x9e3779b97f4a7c15ull^(bytes+k*0x10001ull);
            for(size_t i=0;i<words;++i) {
                x^=x>>12;x^=x<<25;x^=x>>27;
                planes[k][i]=x*0x2545f4914f6cdd1dull;
            }
        }
        // Warm the exact buffers once, then collect independent medians.
        sink^=run_fp4(planes[0].data(),planes[1].data(),planes[2].data(),planes[3].data(),words,1);
        std::vector<double> samples;samples.reserve(repeats);
        uint64_t checksum=0;
        for(unsigned r=0;r<repeats;++r) {
            auto start=Clock::now();
            checksum^=run_fp4(planes[0].data(),planes[1].data(),planes[2].data(),planes[3].data(),words,rounds);
            auto stop=Clock::now();
            samples.push_back(std::chrono::duration<double,std::milli>(stop-start).count());
        }
        const double ms=median(samples);
        const double nodes=static_cast<double>(words)*64.0*rounds;
        const double rate=nodes/(ms/1000.0);
        sink^=checksum;
        std::cout<<actual<<","<<(words*64)<<","<<rounds<<","
                 <<std::fixed<<std::setprecision(4)<<ms<<","
                 <<std::setprecision(0)<<rate<<","<<checksum<<"\n";
    }
    return sink==0x12345678u ? 1 : 0;
}
