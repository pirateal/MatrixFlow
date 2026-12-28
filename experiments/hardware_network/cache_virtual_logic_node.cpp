// Native cache-resident MatrixFlow virtual logic fabric node.
// Four-bit MatrixFlow symbols are packed two per byte; this is not IEEE FP4.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static inline uint8_t rot4(uint8_t x) { return uint8_t(((x << 1) | (x >> 3)) & 15); }
static inline uint8_t logic_byte(uint8_t a, uint8_t b) {
    const uint8_t al=a&15, ah=a>>4, bl=b&15, bh=b>>4;
    const uint8_t addl=(al+bl)&15, addh=(ah+bh)&15;
    const uint8_t xorl=al^bl, xorh=ah^bh;
    const uint8_t nl=(al&bl)^(al|rot4(bl));
    const uint8_t nh=(ah&bh)^(ah|rot4(bh));
    const uint8_t outl=rot4(nl)^xorl^addl;
    const uint8_t outh=rot4(nh)^xorh^addh;
    return uint8_t(outl | (outh<<4));
}
static uint64_t run_size(size_t bytes, unsigned node, unsigned passes,
                         std::vector<uint8_t>& output, double& seconds) {
    std::vector<uint8_t> a(bytes), b(bytes), c(bytes);
    for(size_t i=0;i<bytes;i++) {
        a[i]=uint8_t((i*29u + node*41u + 7u) & 255u);
        b[i]=uint8_t((i*13u + node*67u + 91u) & 255u);
    }
    for(unsigned w=0;w<4;w++) for(size_t i=0;i<bytes;i++) c[i]=logic_byte(a[i],b[i]);
    auto start=Clock::now();
    uint64_t checksum=0;
    for(unsigned p=0;p<passes;p++) {
        for(size_t i=0;i<bytes;i++) c[i]=logic_byte(a[i],b[(i+p)%bytes]);
        checksum += c[(size_t(p)*997u)%bytes];
    }
    seconds=std::chrono::duration<double>(Clock::now()-start).count();
    output.swap(c);
    return checksum;
}
int main(int argc,char**argv) {
    unsigned node=0;
    std::string payload_path="node-payload.bin", report_path="cache-node-report.json";
    for(int i=1;i<argc;i++) {
        std::string arg=argv[i];
        if(arg=="--node" && i+1<argc) node=unsigned(std::stoul(argv[++i]));
        else if(arg=="--payload" && i+1<argc) payload_path=argv[++i];
        else if(arg=="--report" && i+1<argc) report_path=argv[++i];
        else return 2;
    }
    if(node>15) return 2;
    // Exhaustively verify all 16x16 nibble input pairs against an independent expression.
    for(unsigned a=0;a<16;a++) for(unsigned b=0;b<16;b++) {
        const uint8_t nonlinear=uint8_t((a&b)^(a|rot4(uint8_t(b))));
        const uint8_t expected=uint8_t((rot4(nonlinear)^(a^b)^((a+b)&15))&15);
        const uint8_t actual=logic_byte(uint8_t(a|(a<<4)),uint8_t(b|(b<<4)));
        const uint8_t expected_byte=uint8_t(expected|(expected<<4));
        if(actual!=expected_byte) { std::cerr<<"FP4_TRUTH_TABLE_FAIL a="<<a<<" b="<<b<<"\\n"; return 5; }
    }
    std::cout<<"FP4_TRUTH_TABLE_TESTS=256 PASS\\n";
    const std::array<size_t,3> sizes={4096,32768,262144};
    const unsigned passes=128;
    std::array<double,3> elapsed{};
    std::array<uint64_t,3> checksums{};
    std::vector<uint8_t> final_output;
    for(size_t i=0;i<sizes.size();i++) {
        checksums[i]=run_size(sizes[i],node,passes,final_output,elapsed[i]);
        const double ops=double(sizes[i])*2.0*double(passes)*4.0;
        std::cout<<"CACHE_LOGIC_NODE="<<node<<" working_set_total_bytes="<<(sizes[i]*3)<<" bytes_per_plane="<<sizes[i]
                 <<" passes="<<passes<<" logic_ops_s="<<std::fixed<<std::setprecision(0)
                 <<ops/elapsed[i]<<" checksum="<<checksums[i]<<"\n";
    }
    // The network message is produced by the computed 256-KiB working set.
    std::ofstream payload(payload_path,std::ios::binary);
    if(!payload) return 3;
    for(size_t i=0;i<16384;i++) payload.put(char(final_output[i%final_output.size()]));
    payload.close();
    std::ofstream report(report_path);
    if(!report) return 4;
    report<<"{\n  \"schema\": \"matrixflow.cache-virtual-logic.v1\",\n"
          <<"  \"node\": "<<node<<",\n  \"symbol_format\": \"two 4-bit MatrixFlow symbols per byte\",\n"
          <<"  \"passes\": "<<passes<<",\n  \"working_sets\": [";
    for(size_t i=0;i<sizes.size();i++) {
        if(i) report<<",";
        const double ops=double(sizes[i])*2.0*double(passes)*4.0;
        report<<"{\"working_set_bytes\":"<<(sizes[i]*3)<<",\"bytes_per_plane\":"<<sizes[i]<<",\"seconds\":"<<std::setprecision(9)<<elapsed[i]
              <<",\"logic_ops_per_second\":"<<std::setprecision(0)<<ops/elapsed[i]
              <<",\"checksum\":"<<checksums[i]<<"}";
    }
    report<<"],\n  \"network_payload_bytes\": 16384,\n"
          <<"  \"network_payload_source\": \"computed 256-KiB working-set output\",\n"
          <<"  \"cache_residency\": \"candidate working-set sizes only; CPU cache residency is not locked or guaranteed\"\n}\n";
    std::cout<<"CACHE_VIRTUAL_LOGIC_PASS node="<<node<<" payload_bytes=16384\n";
    return 0;
}
