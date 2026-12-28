#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
constexpr std::size_t SYMBOLS = 16;
constexpr std::size_t LANES = 64;
constexpr std::size_t RING_SIZE = 4096;
constexpr std::uint32_t MASK = 15;

struct alignas(64) Packet {
    std::uint32_t sequence;
    std::uint16_t source;
    std::uint16_t destination;
    std::uint8_t length;
    std::uint8_t flags;
    std::uint8_t payload[SYMBOLS];
    std::uint8_t checksum;
    std::uint8_t reserved[32];
};
static_assert(sizeof(Packet) == 64, "one packet must occupy one cache line");

struct alignas(64) Descriptor {
    std::uint32_t packet_index;
    std::uint32_t length;
    std::uint32_t status;
    std::uint32_t route;
    std::uint8_t padding[48];
};
static_assert(sizeof(Descriptor) == 64, "one descriptor must occupy one cache line");

static inline std::uint8_t nonlinear_fp4(std::uint8_t x) {
    // Small deterministic nonlinear symbol transform over Z16.
    return static_cast<std::uint8_t>((x * x + 3u * x + 5u) & MASK);
}

static std::uint8_t checksum(const Packet& p) {
    std::uint8_t v = static_cast<std::uint8_t>(p.sequence ^ p.source ^ p.destination ^ p.length ^ p.flags);
    for (auto x : p.payload) v ^= x;
    return v;
}

static void initialise(std::vector<Packet>& packets, std::vector<Descriptor>& desc) {
    for (std::size_t i=0;i<packets.size();++i) {
        auto& p=packets[i];
        p.sequence=static_cast<std::uint32_t>(i);
        p.source=static_cast<std::uint16_t>(i%251);
        p.destination=static_cast<std::uint16_t>((i*7+3)%251);
        p.length=SYMBOLS; p.flags=static_cast<std::uint8_t>(i&3);
        for (std::size_t j=0;j<SYMBOLS;++j) p.payload[j]=static_cast<std::uint8_t>((i*13+j*7+(i>>3))&MASK);
        p.checksum=checksum(p);
        desc[i].packet_index=static_cast<std::uint32_t>(i);
        desc[i].length=SYMBOLS; desc[i].status=0; desc[i].route=p.destination;
    }
}

static void scalar_datapath(const std::vector<Packet>& in, std::vector<Packet>& out,
                            const std::vector<Descriptor>& desc) {
    for (std::size_t i=0;i<in.size();++i) {
        out[i]=in[i];
        if (desc[i].length!=SYMBOLS || in[i].checksum!=checksum(in[i])) {
            out[i].flags|=0x80; continue;
        }
        for (std::size_t j=0;j<SYMBOLS;++j) out[i].payload[j]=nonlinear_fp4(in[i].payload[j]);
        out[i].checksum=checksum(out[i]);
    }
}

static void bitsliced_datapath(const std::vector<Packet>& in, std::vector<Packet>& out,
                               const std::vector<Descriptor>& desc) {
    static const std::array<std::uint8_t,16> lut=[] {
        std::array<std::uint8_t,16> t{};
        for (unsigned i=0;i<16;++i) t[i]=nonlinear_fp4(static_cast<std::uint8_t>(i));
        return t;
    }();
    for (std::size_t base=0;base<in.size();base+=LANES) {
        std::uint64_t valid=~std::uint64_t{0};
        for (std::size_t lane=0;lane<LANES;++lane) {
            const auto& p=in[base+lane];
            if (desc[base+lane].length!=SYMBOLS || p.checksum!=checksum(p)) valid &= ~(std::uint64_t{1}<<lane);
            out[base+lane]=p;
        }
        for (std::size_t s=0;s<SYMBOLS;++s) {
            std::uint64_t inbits[4]{};
            for (std::size_t lane=0;lane<LANES;++lane) {
                const auto x=in[base+lane].payload[s];
                for (unsigned b=0;b<4;++b) if ((x>>b)&1u) inbits[b]|=(std::uint64_t{1}<<lane);
            }
            std::uint64_t outbits[4]{};
            for (unsigned value=0;value<16;++value) {
                std::uint64_t term=valid;
                for (unsigned b=0;b<4;++b)
                    term &= ((value>>b)&1u) ? inbits[b] : ~inbits[b];
                const auto y=lut[value];
                for (unsigned b=0;b<4;++b) if ((y>>b)&1u) outbits[b]|=term;
            }
            for (std::size_t lane=0;lane<LANES;++lane) {
                std::uint8_t y=0;
                for (unsigned b=0;b<4;++b) if ((outbits[b]>>lane)&1u) y|=static_cast<std::uint8_t>(1u<<b);
                out[base+lane].payload[s]=y;
            }
        }
        for (std::size_t lane=0;lane<LANES;++lane) {
            auto& p=out[base+lane];
            if ((valid>>lane)&1u) p.checksum=checksum(p);
            else p.flags|=0x80;
        }
    }
}

static bool equal_packet(const Packet& a,const Packet& b) {
    return a.sequence==b.sequence && a.source==b.source && a.destination==b.destination &&
        a.length==b.length && a.flags==b.flags && a.checksum==b.checksum &&
        std::memcmp(a.payload,b.payload,SYMBOLS)==0;
}
static std::uint64_t digest_packets(const std::vector<Packet>& p) {
    std::uint64_t h=1469598103934665603ull;
    for (const auto& x:p) {
        const auto* q=reinterpret_cast<const std::uint8_t*>(&x);
        for (std::size_t i=0;i<32;++i) { h^=q[i]; h*=1099511628211ull; }
    }
    return h;
}
static double median(std::vector<double> v) {
    std::sort(v.begin(),v.end()); return v[v.size()/2];
}

int main(int argc,char** argv) {
    std::size_t count=RING_SIZE;
    if (argc>1) count=static_cast<std::size_t>(std::stoull(argv[1]));
    count=(count/LANES)*LANES;
    if (count<LANES) { std::cerr<<"packet count must be at least 64\n"; return 2; }
    std::vector<Packet> input(count), scalar(count), sliced(count);
    std::vector<Descriptor> descriptors(count);
    initialise(input,descriptors);

    scalar_datapath(input,scalar,descriptors);
    bitsliced_datapath(input,sliced,descriptors);
    std::size_t mismatches=0;
    for (std::size_t i=0;i<count;++i) if (!equal_packet(scalar[i],sliced[i])) ++mismatches;
    if (mismatches) { std::cerr<<"SELF_TEST_FAIL mismatches="<<mismatches<<"\n"; return 1; }

    constexpr int samples=5;
    std::vector<double> scalar_times,sliced_times;
    for (int sample=0;sample<samples;++sample) {
        auto t0=Clock::now(); scalar_datapath(input,scalar,descriptors); auto t1=Clock::now();
        bitsliced_datapath(input,sliced,descriptors); auto t2=Clock::now();
        scalar_times.push_back(std::chrono::duration<double>(t1-t0).count());
        sliced_times.push_back(std::chrono::duration<double>(t2-t1).count());
        if (digest_packets(scalar)!=digest_packets(sliced)) { std::cerr<<"CHECKSUM_MISMATCH\n"; return 1; }
    }
    const double st=median(scalar_times), bt=median(sliced_times);
    const double pps_scalar=static_cast<double>(count)/st, pps_bitsliced=static_cast<double>(count)/bt;
    const double mib=(static_cast<double>(count)*sizeof(Packet)*2.0)/(1024.0*1024.0);
    std::cout<<std::fixed<<std::setprecision(6)
      <<"MATRIXFLOW_CACHE_NIC_PASS packets="<<count
      <<" lanes_per_batch="<<LANES
      <<" packet_bytes="<<sizeof(Packet)
      <<" descriptor_bytes="<<sizeof(Descriptor)
      <<" input_output_working_set_mib="<<mib
      <<" mismatches=0 digest="<<digest_packets(sliced)<<"\n"
      <<"SCALAR median_seconds="<<st<<" packets_per_second="<<std::setprecision(0)<<pps_scalar<<"\n"
      <<"BITSLICE median_seconds="<<std::setprecision(6)<<bt<<" packets_per_second="<<std::setprecision(0)<<pps_bitsliced<<"\n"
      <<"THROUGHPUT_RATIO="<<std::setprecision(3)<<(pps_bitsliced/pps_scalar)<<"x\n";
    return 0;
}
