// MatrixFlow Pass37: amortize packing by keeping bit-plane state resident across rounds.
#define MATRIXFLOW_PASS36_LIBRARY_ONLY
#include "fp4_transpose_cache_benchmark.cpp"

static double median37(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}
static uint64_t hash37(const std::vector<uint8_t>& values) {
    uint64_t h = 1469598103934665603ull;
    for (uint8_t v : values) { h ^= v; h *= 1099511628211ull; }
    return h;
}

static bool benchmark37(size_t nodes, unsigned rounds, unsigned repeats, unsigned& break_even_rounds) {
    std::vector<uint8_t> input(nodes), expected(nodes), work(nodes), decoded(nodes);
    uint32_t seed=0x4d463337u ^ static_cast<uint32_t>(nodes);
    for(size_t i=0;i<nodes;++i) {
        seed=seed*1664525u+1013904223u;
        input[i]=static_cast<uint8_t>((seed>>28)&15u);
    }
    expected=input;
    run_scalar35(expected,rounds);

    Planes35 initial_planes(nodes),working_planes(nodes);
    encode_avx2_36(input,initial_planes);
    Planes35 validation_planes=initial_planes;
    run_bitsliced35(validation_planes,rounds);
    decode_swar36(validation_planes,decoded);
    if(decoded!=expected) {
        std::cerr<<"ERROR Pass37 preflight mismatch nodes="<<nodes<<" rounds="<<rounds<<"\n";
        return false;
    }

    std::vector<double> avx2_samples,resident_samples,e2e_samples;
    avx2_samples.reserve(repeats);resident_samples.reserve(repeats);e2e_samples.reserve(repeats);
    uint64_t sink=0;

    auto sample_avx2=[&]() {
        work=input;
        const auto begin=Clock35::now();
        run_avx2_35(work,rounds);
        const auto end=Clock35::now();
        if(work!=expected) throw std::runtime_error("AVX2 byte result mismatch");
        sink^=hash37(work);
        return std::chrono::duration<double,std::milli>(end-begin).count();
    };
    auto sample_resident=[&]() {
        working_planes=initial_planes; // Reset copy is deliberately outside resident timing.
        const auto begin=Clock35::now();
        run_bitsliced35(working_planes,rounds);
        const auto end=Clock35::now();
        decode_swar36(working_planes,decoded);
        if(decoded!=expected) throw std::runtime_error("resident bit-plane result mismatch");
        sink^=hash37(decoded);
        return std::chrono::duration<double,std::milli>(end-begin).count();
    };
    auto sample_packed_e2e=[&]() {
        const auto begin=Clock35::now();
        encode_avx2_36(input,working_planes);
        run_bitsliced35(working_planes,rounds);
        decode_swar36(working_planes,decoded);
        const auto end=Clock35::now();
        if(decoded!=expected) throw std::runtime_error("packed end-to-end result mismatch");
        sink^=hash37(decoded);
        return std::chrono::duration<double,std::milli>(end-begin).count();
    };

    (void)sample_avx2(); (void)sample_resident(); (void)sample_packed_e2e();
    for(unsigned r=0;r<repeats;++r) {
        for(unsigned offset=0;offset<3;++offset) {
            const unsigned variant=(offset+r)%3;
            if(variant==0) avx2_samples.push_back(sample_avx2());
            else if(variant==1) resident_samples.push_back(sample_resident());
            else e2e_samples.push_back(sample_packed_e2e());
        }
    }
    const double avx=median37(avx2_samples);
    const double resident=median37(resident_samples);
    const double e2e=median37(e2e_samples);
    const size_t packed_bytes=((nodes+63u)/64u)*32u;
    const double e2e_ratio=(e2e>0?avx/e2e:0.0);
    if(break_even_rounds==0 && e2e_ratio>1.0) break_even_rounds=rounds;
    std::cout<<"PASS37_RESULT nodes="<<nodes<<" byte_state_bytes="<<nodes
             <<" bitplane_state_bytes="<<packed_bytes<<" rounds="<<rounds
             <<" avx2_byte_ms="<<std::fixed<<std::setprecision(4)<<avx
             <<" bitsliced_resident_ms="<<resident
             <<" bitsliced_pack_once_e2e_ms="<<e2e
             <<" avx2_over_resident="<<std::setprecision(3)<<(resident>0?avx/resident:0)
             <<" avx2_over_pack_once_e2e="<<e2e_ratio
             <<" exact_match=true checksum="<<hash37(expected)<<" sink="<<sink<<"\n";
    return true;
}

int main(int argc,char** argv) {
    unsigned repeats=5,max_rounds=32;
    size_t max_bytes=4u*1024u*1024u;
    bool smoke=false;
    for(int i=1;i<argc;++i) {
        const std::string a=argv[i];
        if(a=="--repeats"&&i+1<argc) repeats=static_cast<unsigned>(std::strtoul(argv[++i],nullptr,10));
        else if(a=="--max-rounds"&&i+1<argc) max_rounds=static_cast<unsigned>(std::strtoul(argv[++i],nullptr,10));
        else if(a=="--max-bytes"&&i+1<argc) max_bytes=static_cast<size_t>(std::strtoull(argv[++i],nullptr,10));
        else if(a=="--smoke") smoke=true;
        else {std::cerr<<"Unknown or incomplete argument: "<<a<<"\n";return 2;}
    }
    if(repeats<3||repeats>51||max_rounds<1||max_bytes<1024) return 2;
    const CpuInfo35 cpu=detect_cpu35();
    std::cout<<"MATRIXFLOW_PASS37_CPU logical_processors="<<cpu.logical
             <<" avx2_supported="<<(cpu.avx2?"true":"false")
             <<" avx2_kernel_compiled="<<(MF35_AVX2_COMPILED?"true":"false")
             <<" l1_data_kb="<<cpu.l1_kb<<" l2_kb="<<cpu.l2_kb
             <<" l3_kb="<<cpu.l3_kb<<" cache_source="<<cpu.cache_source<<"\n";
    if(!MF35_AVX2_COMPILED||!cpu.avx2) {
        std::cerr<<"Pass37 requires an AVX2-enabled build on an AVX2-capable CPU/OS\n";
        return 4;
    }
    const std::array<size_t,5> production_sizes={16u*1024u,64u*1024u,256u*1024u,1u*1024u*1024u,4u*1024u*1024u};
    const std::array<size_t,3> smoke_sizes={1024,4096,16384};
    const std::array<unsigned,7> round_counts={1,2,4,8,16,32,64};
    const size_t* sizes=smoke?smoke_sizes.data():production_sizes.data();
    const size_t size_count=smoke?smoke_sizes.size():production_sizes.size();
    std::cout<<"PASS37_COLUMNS nodes,byte_state_bytes,bitplane_state_bytes,rounds,avx2_byte_ms,bitsliced_resident_ms,bitsliced_pack_once_e2e_ms,avx2_over_resident,avx2_over_pack_once_e2e,exact_match\n";
    for(size_t si=0;si<size_count;++si) {
        const size_t nodes=sizes[si];
        if(nodes>max_bytes) continue;
        unsigned break_even_rounds=0;
        for(size_t ri=0;ri<round_counts.size();++ri) {
            const unsigned rounds=round_counts[ri];
            if(rounds>max_rounds) continue;
            try {
                if(!benchmark37(nodes,rounds,repeats,break_even_rounds)) return 1;
            } catch(const std::exception& e) {
                std::cerr<<"Pass37 failure nodes="<<nodes<<" rounds="<<rounds<<": "<<e.what()<<"\n";
                return 3;
            }
        }
        if(break_even_rounds==0)
            std::cout<<"PASS37_BREAK_EVEN nodes="<<nodes<<" rounds=not_reached\n";
        else
            std::cout<<"PASS37_BREAK_EVEN nodes="<<nodes<<" rounds="<<break_even_rounds<<"\n";
    }
    return 0;
}
