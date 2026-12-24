// Pass45: packed end-to-end benchmark using the integrated Pass44 ANF S-box kernel.
#define MATRIXFLOW_PASS16_LIBRARY_ONLY
#include "fp4_weighted_4d_avx2.cpp"
#define MATRIXFLOW_PASS36_LIBRARY_ONLY
#include "fp4_transpose_cache_benchmark.cpp"

#include <cstring>
#include <stdexcept>

static uint64_t sink45=0;

static P4 pack_tile_avx2_45(const Grid& grid) {
    const __m256i lo=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(grid.data()));
    const __m256i hi=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(grid.data()+32));
    return {
        uint64_t(movemask_shift36<7>(lo))|(uint64_t(movemask_shift36<7>(hi))<<32),
        uint64_t(movemask_shift36<6>(lo))|(uint64_t(movemask_shift36<6>(hi))<<32),
        uint64_t(movemask_shift36<5>(lo))|(uint64_t(movemask_shift36<5>(hi))<<32),
        uint64_t(movemask_shift36<4>(lo))|(uint64_t(movemask_shift36<4>(hi))<<32)
    };
}

static void pack_tiles_avx2_45(const std::vector<Grid>& bytes,std::vector<P4>& planes) {
    if(bytes.size()!=planes.size()) throw std::runtime_error("Pass45 pack size mismatch");
    for(size_t tile=0;tile<bytes.size();++tile) planes[tile]=pack_tile_avx2_45(bytes[tile]);
}

static void unpack_tiles_swar_45(const std::vector<P4>& planes,std::vector<Grid>& bytes) {
    if(planes.size()!=bytes.size()) throw std::runtime_error("Pass45 unpack size mismatch");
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

static double median45(std::vector<double> v) {
    std::sort(v.begin(),v.end());
    return v[v.size()/2];
}

static bool run_case45(int side,int iterations,int repeats) {
    if(side<2||side>32||iterations<1||repeats<3||repeats>51) return false;
    const int tile_count=side*side*side*side;
    std::vector<Grid> state(tile_count),input(tile_count);
    uint32_t seed=0x4d463432u;
    for(int tile=0;tile<tile_count;++tile) for(int node=0;node<64;++node) {
        seed=seed*1664525u+1013904223u;state[tile][node]=static_cast<uint8_t>((seed>>24)&15u);
        seed=seed*1664525u+1013904223u;input[tile][node]=static_cast<uint8_t>((seed>>24)&15u);
    }
    init_mul();
    Masks masks;
    const std::vector<Grid> expected=run_scalar(state,input,side,iterations);
    const std::vector<Grid> avx_check=run_avx2(state,input,side,iterations);
    if(avx_check!=expected) {
        std::cerr<<"Pass45 AVX2 weighted lattice mismatch at side="<<side<<"\n";
        return false;
    }

    std::vector<P4> packed_state(tile_count),packed_input(tile_count);
    pack_tiles_avx2_45(state,packed_state);
    pack_tiles_avx2_45(input,packed_input);
    const std::vector<P4> pass14_check=run_bits(packed_state,packed_input,side,iterations,masks);
    const std::vector<P4> anf_check=run_bits_optimized_anf(packed_state,packed_input,side,iterations,masks);
    std::vector<Grid> decoded_pass14(tile_count),decoded_anf(tile_count);
    unpack_tiles_swar_45(pass14_check,decoded_pass14);
    unpack_tiles_swar_45(anf_check,decoded_anf);
    if(decoded_pass14!=expected||decoded_anf!=expected) {
        std::cerr<<"Pass45 packed exactness mismatch at side="<<side<<"\n";
        return false;
    }

    auto sample_avx=[&]() {
        const auto begin=Clock35::now();
        const std::vector<Grid> output=run_avx2(state,input,side,iterations);
        const auto end=Clock35::now();
        if(output!=expected) throw std::runtime_error("Pass45 timed AVX2 mismatch");
        sink45^=checksum_scalar(output);
        return std::chrono::duration<double,std::milli>(end-begin).count();
    };
    auto sample_pass14=[&]() {
        const auto begin=Clock35::now();
        const std::vector<P4> output=run_bits(packed_state,packed_input,side,iterations,masks);
        const auto end=Clock35::now();
        std::vector<Grid> check(tile_count);
        unpack_tiles_swar_45(output,check);
        if(check!=expected) throw std::runtime_error("Pass45 timed Pass14 mismatch");
        sink45^=checksum_scalar(check);
        return std::chrono::duration<double,std::milli>(end-begin).count();
    };
    auto sample_anf_resident=[&]() {
        const auto begin=Clock35::now();
        const std::vector<P4> output=run_bits_optimized_anf(packed_state,packed_input,side,iterations,masks);
        const auto end=Clock35::now();
        std::vector<Grid> check(tile_count);
        unpack_tiles_swar_45(output,check);
        if(check!=expected) throw std::runtime_error("Pass45 timed ANF resident mismatch");
        sink45^=checksum_scalar(check);
        return std::chrono::duration<double,std::milli>(end-begin).count();
    };
    auto sample_anf_e2e=[&]() {
        const auto begin=Clock35::now();
        std::vector<P4> state_planes(tile_count),input_planes(tile_count);
        pack_tiles_avx2_45(state,state_planes);
        pack_tiles_avx2_45(input,input_planes);
        const std::vector<P4> output=run_bits_optimized_anf(state_planes,input_planes,side,iterations,masks);
        std::vector<Grid> check(tile_count);
        unpack_tiles_swar_45(output,check);
        const auto end=Clock35::now();
        if(check!=expected) throw std::runtime_error("Pass45 timed ANF E2E mismatch");
        sink45^=checksum_scalar(check);
        return std::chrono::duration<double,std::milli>(end-begin).count();
    };

    (void)sample_avx();(void)sample_pass14();(void)sample_anf_resident();(void)sample_anf_e2e();
    std::vector<double> avx_samples,pass14_samples,anf_samples,e2e_samples;
    avx_samples.reserve(repeats);pass14_samples.reserve(repeats);
    anf_samples.reserve(repeats);e2e_samples.reserve(repeats);
    for(int repeat=0;repeat<repeats;++repeat) {
        for(int offset=0;offset<4;++offset) {
            const int variant=(offset+repeat)%4;
            if(variant==0) avx_samples.push_back(sample_avx());
            else if(variant==1) pass14_samples.push_back(sample_pass14());
            else if(variant==2) anf_samples.push_back(sample_anf_resident());
            else e2e_samples.push_back(sample_anf_e2e());
        }
    }
    const double avx=median45(avx_samples);
    const double pass14=median45(pass14_samples);
    const double anf=median45(anf_samples);
    const double e2e=median45(e2e_samples);
    const uint64_t nodes=static_cast<uint64_t>(tile_count)*64u;
    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"topology\":\"heterogeneous_weighted_4d_torus\",\"tiles_per_axis\":"<<side
      <<",\"nodes\":"<<nodes<<",\"iterations\":"<<iterations
      <<",\"exact_match\":true"
      <<",\"byte_state_and_input_bytes\":"<<nodes*2u
      <<",\"bitplane_state_and_input_bytes\":"<<static_cast<uint64_t>(tile_count)*64u
      <<",\"avx2_byte_ms\":"<<avx
      <<",\"pass14_resident_bit_slice_ms\":"<<pass14
      <<",\"anf_resident_bit_slice_ms\":"<<anf
      <<",\"anf_pack_compute_unpack_e2e_ms\":"<<e2e
      <<",\"avx2_over_anf_e2e\":"<<(e2e>0?avx/e2e:0.0)
      <<",\"pass14_over_anf_resident\":"<<(anf>0?pass14/anf:0.0)
      <<",\"production_coeff_table_anf\":true"
      <<",\"coefficient_table_bytes\":"<<sizeof(COEFF_TABLE47)
      <<",\"checksum\":"<<checksum_scalar(expected)<<",\"sink\":"<<sink45<<"}\n";
    return true;
}

int main(int argc,char**argv) {
    int side=12,iterations=4,repeats=5;
    bool smoke=false;
    for(int i=1;i<argc;++i) {
        const std::string arg=argv[i];
        if(arg=="--smoke") smoke=true;
        else if(arg=="--tiles"&&i+1<argc) side=std::atoi(argv[++i]);
        else if(arg=="--iterations"&&i+1<argc) iterations=std::atoi(argv[++i]);
        else if(arg=="--repeats"&&i+1<argc) repeats=std::atoi(argv[++i]);
        else {std::cerr<<"Unknown or incomplete argument: "<<arg<<"\n";return 2;}
    }
    if(smoke){side=2;iterations=2;repeats=3;}
    const CpuInfo35 cpu=detect_cpu35();
    std::cout<<"MATRIXFLOW_PASS45_CPU logical_processors="<<cpu.logical
      <<" avx2_supported="<<(cpu.avx2?"true":"false")
      <<" avx2_kernel_compiled="<<(MF35_AVX2_COMPILED?"true":"false")
      <<" l1_data_kb="<<cpu.l1_kb<<" l2_kb="<<cpu.l2_kb
      <<" l3_kb="<<cpu.l3_kb<<" cache_source="<<cpu.cache_source<<"\n";
    if(!cpu.avx2||!MF35_AVX2_COMPILED||!avx2_available_pass16()) {
        std::cerr<<"Pass45 requires AVX2 enabled by both CPU and OS\n";
        return 4;
    }
    try {
        if(!run_case45(side,iterations,repeats)) return 3;
    } catch(const std::exception& error) {
        std::cerr<<"Pass45 failure: "<<error.what()<<"\n";
        return 5;
    }
    return 0;
}
