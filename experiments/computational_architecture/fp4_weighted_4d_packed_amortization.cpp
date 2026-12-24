// Pass 38: packed-state amortization on the real heterogeneous weighted 4D MatrixFlow lattice.
#define MATRIXFLOW_PASS16_LIBRARY_ONLY
#include "fp4_weighted_4d_avx2.cpp"
#define MATRIXFLOW_PASS36_LIBRARY_ONLY
#include "fp4_transpose_cache_benchmark.cpp"

#include <cstring>
#include <stdexcept>

static uint64_t sink38=0;
static double median38(std::vector<double> v) {
    std::sort(v.begin(),v.end());
    return v[v.size()/2];
}

static P4 pack_tile_avx2_38(const Grid& grid) {
    const __m256i lo=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(grid.data()));
    const __m256i hi=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(grid.data()+32));
    return {
        uint64_t(movemask_shift36<7>(lo))|(uint64_t(movemask_shift36<7>(hi))<<32),
        uint64_t(movemask_shift36<6>(lo))|(uint64_t(movemask_shift36<6>(hi))<<32),
        uint64_t(movemask_shift36<5>(lo))|(uint64_t(movemask_shift36<5>(hi))<<32),
        uint64_t(movemask_shift36<4>(lo))|(uint64_t(movemask_shift36<4>(hi))<<32)
    };
}

static void pack_tiles_avx2_38(const std::vector<Grid>& bytes,std::vector<P4>& planes) {
    if(bytes.size()!=planes.size()) throw std::runtime_error("Pass38 pack size mismatch");
    for(size_t tile=0;tile<bytes.size();++tile) planes[tile]=pack_tile_avx2_38(bytes[tile]);
}

static void unpack_tiles_swar_38(const std::vector<P4>& planes,std::vector<Grid>& bytes) {
    if(planes.size()!=bytes.size()) throw std::runtime_error("Pass38 unpack size mismatch");
    for(size_t tile=0;tile<planes.size();++tile) {
        for(unsigned offset=0;offset<64;offset+=8) {
            uint64_t out=0;
            for(unsigned bit=0;bit<4;++bit) {
                const uint8_t chunk=static_cast<uint8_t>((planes[tile][bit]>>offset)&0xffu);
                out|=(spread_eight_bits36(chunk)<<bit);
            }
            std::memcpy(bytes[tile].data()+offset,&out,sizeof(out));
        }
    }
}

static bool run_case38(int side,int iterations,int repeats) {
    if(side<2||side>32||iterations<1||repeats<3||repeats>51) return false;
    const int tile_count=side*side*side*side;
    const size_t nodes=static_cast<size_t>(tile_count)*64u;
    std::vector<Grid> state(tile_count),input(tile_count);
    uint32_t seed=0x4d463432u;
    for(int tile=0;tile<tile_count;++tile) for(int i=0;i<64;++i) {
        seed=seed*1664525u+1013904223u;state[tile][i]=static_cast<uint8_t>((seed>>24)&15u);
        seed=seed*1664525u+1013904223u;input[tile][i]=static_cast<uint8_t>((seed>>24)&15u);
    }
    init_mul();
    Masks masks;

    // Independent scalar oracle and exactness preflight for both optimized representations.
    const std::vector<Grid> expected=run_scalar(state,input,side,iterations);
    const std::vector<Grid> avx_check=run_avx2(state,input,side,iterations);
    if(avx_check!=expected) {
        std::cerr<<"Pass38 AVX2 weighted lattice mismatch at side="<<side<<"\n";
        return false;
    }
    std::vector<P4> packed_state(tile_count),packed_input(tile_count);
    pack_tiles_avx2_38(state,packed_state);
    pack_tiles_avx2_38(input,packed_input);
    const std::vector<P4> bit_check=run_bits(packed_state,packed_input,side,iterations,masks);
    std::vector<Grid> decoded(tile_count);
    unpack_tiles_swar_38(bit_check,decoded);
    if(decoded!=expected) {
        std::cerr<<"Pass38 bit-sliced weighted lattice mismatch at side="<<side<<"\n";
        return false;
    }

    std::vector<double> avx_samples,resident_samples,e2e_samples;
    avx_samples.reserve(repeats);resident_samples.reserve(repeats);e2e_samples.reserve(repeats);
    auto sample_avx=[&]() {
        const auto begin=Clock35::now();
        const std::vector<Grid> output=run_avx2(state,input,side,iterations);
        const auto end=Clock35::now();
        if(output!=expected) throw std::runtime_error("Pass38 timed AVX2 output mismatch");
        sink38^=checksum_scalar(output);
        return std::chrono::duration<double,std::milli>(end-begin).count();
    };
    auto sample_resident=[&]() {
        const auto begin=Clock35::now();
        const std::vector<P4> output=run_bits(packed_state,packed_input,side,iterations,masks);
        const auto end=Clock35::now();
        std::vector<Grid> check(tile_count);
        unpack_tiles_swar_38(output,check);
        if(check!=expected) throw std::runtime_error("Pass38 timed resident output mismatch");
        sink38^=checksum_scalar(check);
        return std::chrono::duration<double,std::milli>(end-begin).count();
    };
    auto sample_e2e=[&]() {
        const auto begin=Clock35::now();
        std::vector<P4> state_planes(tile_count),input_planes(tile_count);
        pack_tiles_avx2_38(state,state_planes);
        pack_tiles_avx2_38(input,input_planes);
        const std::vector<P4> output=run_bits(state_planes,input_planes,side,iterations,masks);
        std::vector<Grid> check(tile_count);
        unpack_tiles_swar_38(output,check);
        const auto end=Clock35::now();
        if(check!=expected) throw std::runtime_error("Pass38 timed packed E2E output mismatch");
        sink38^=checksum_scalar(check);
        return std::chrono::duration<double,std::milli>(end-begin).count();
    };

    // Warm every path; rotate the measurement order to reduce systematic bias.
    (void)sample_avx();(void)sample_resident();(void)sample_e2e();
    for(int repeat=0;repeat<repeats;++repeat) {
        for(int offset=0;offset<3;++offset) {
            const int variant=(offset+repeat)%3;
            if(variant==0) avx_samples.push_back(sample_avx());
            else if(variant==1) resident_samples.push_back(sample_resident());
            else e2e_samples.push_back(sample_e2e());
        }
    }
    const double avx=median38(avx_samples);
    const double resident=median38(resident_samples);
    const double e2e=median38(e2e_samples);
    const size_t byte_payload=nodes*2u;
    const size_t bit_payload=static_cast<size_t>(tile_count)*64u;
    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"topology\":\"heterogeneous_weighted_4d_torus\",\"tiles_per_axis\":"<<side
      <<",\"nodes\":"<<nodes<<",\"iterations\":"<<iterations
      <<",\"byte_state_and_input_bytes\":"<<byte_payload
      <<",\"bitplane_state_and_input_bytes\":"<<bit_payload
      <<",\"exact_match\":true"
      <<",\"avx2_byte_ms\":"<<avx
      <<",\"bitsliced_resident_ms\":"<<resident
      <<",\"bitsliced_pack_once_e2e_ms\":"<<e2e
      <<",\"avx2_over_resident\":"<<(resident>0?avx/resident:0.0)
      <<",\"avx2_over_pack_once_e2e\":"<<(e2e>0?avx/e2e:0.0)
      <<",\"checksum\":"<<checksum_scalar(expected)<<",\"sink\":"<<sink38<<"}\n";
    return true;
}

int main(int argc,char** argv) {
    int side=12,iterations=4,repeats=5;
    bool smoke=false;
    for(int i=1;i<argc;++i) {
        const std::string arg=argv[i];
        if(arg=="--tiles"&&i+1<argc) side=std::atoi(argv[++i]);
        else if(arg=="--iterations"&&i+1<argc) iterations=std::atoi(argv[++i]);
        else if(arg=="--repeats"&&i+1<argc) repeats=std::atoi(argv[++i]);
        else if(arg=="--smoke") smoke=true;
        else {std::cerr<<"Unknown or incomplete argument: "<<arg<<"\n";return 2;}
    }
    if(smoke){side=2;iterations=2;repeats=3;}
    const CpuInfo35 cpu=detect_cpu35();
    std::cout<<"MATRIXFLOW_PASS38_CPU logical_processors="<<cpu.logical
      <<" avx2_supported="<<(cpu.avx2?"true":"false")
      <<" avx2_kernel_compiled="<<(MF35_AVX2_COMPILED?"true":"false")
      <<" l1_data_kb="<<cpu.l1_kb<<" l2_kb="<<cpu.l2_kb
      <<" l3_kb="<<cpu.l3_kb<<" cache_source="<<cpu.cache_source<<"\n";
    if(!cpu.avx2||!MF35_AVX2_COMPILED||!avx2_available_pass16()) {
        std::cerr<<"Pass38 requires AVX2 enabled by both CPU and OS\n";
        return 4;
    }
    try {
        if(!run_case38(side,iterations,repeats)) return 3;
    } catch(const std::exception& error) {
        std::cerr<<"Pass38 failure: "<<error.what()<<"\n";
        return 5;
    }
    return 0;
}
