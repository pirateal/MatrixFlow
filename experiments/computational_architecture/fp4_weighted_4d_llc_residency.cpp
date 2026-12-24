// Pass48: map the weighted 4D ANF lattice across the 260 MiB LLC boundary.
#define main pass48_mesh_reference_main
#include "fp4_weighted_4d_mesh.cpp"
#undef main

#include <stdexcept>

static uint64_t checksum48(const std::vector<P4>& values) {
    uint64_t sum=0x9e3779b97f4a7c15ULL;
    for(const P4& tile:values) for(int bit=0;bit<4;++bit)
        sum^=tile[bit]+0x9e3779b97f4a7c15ULL+(sum<<6)+(sum>>2);
    return sum;
}

static double median48(std::vector<double> samples) {
    std::sort(samples.begin(),samples.end());
    return samples[samples.size()/2];
}

static uint64_t sink48=0;

struct Timed48 { double ms; uint64_t checksum; };

template<typename Function>
static Timed48 timed48(Function&& fn,uint64_t expected_checksum,const char* label) {
    const auto begin=Clock::now();
    const std::vector<P4> output=fn();
    const auto end=Clock::now();
    const uint64_t checksum=checksum48(output);
    if(checksum!=expected_checksum)
        throw std::runtime_error(std::string("Pass48 timed checksum mismatch: ")+label);
    sink48^=checksum;
    return {std::chrono::duration<double,std::milli>(end-begin).count(),checksum};
}

static bool run_case48(int side,int iterations,int repeats) {
    if(side<2||side>48||iterations<1||repeats<3||repeats>15) return false;
    const int tile_count=side*side*side*side;
    std::vector<P4> state(tile_count),input(tile_count);
    uint64_t seed=0x4d4634389e3779b9ULL;
    for(int tile=0;tile<tile_count;++tile) for(int plane=0;plane<4;++plane) {
        seed^=seed>>12;seed^=seed<<25;seed^=seed>>27;
        state[tile][plane]=seed*0x2545F4914F6CDD1DULL;
        seed^=seed>>12;seed^=seed<<25;seed^=seed>>27;
        input[tile][plane]=seed*0x2545F4914F6CDD1DULL;
    }

    init_mul();
    Masks masks;
    uint64_t expected_checksum=0;
    {
        const std::vector<P4> formula=
            run_bits_optimized_anf_formula(state,input,side,iterations,masks);
        const std::vector<P4> preferred=
            run_bits_optimized_anf(state,input,side,iterations,masks);
        if(formula!=preferred) {
            std::cerr<<"Pass48 formula/table exactness mismatch at side="<<side<<"\n";
            return false;
        }
        expected_checksum=checksum48(formula);
    }

    if(side==2) {
        std::vector<Grid> byte_state(tile_count),byte_input(tile_count);
        for(int tile=0;tile<tile_count;++tile) {
            byte_state[tile]=dec(state[tile]);
            byte_input[tile]=dec(input[tile]);
        }
        const std::vector<Grid> scalar=run_scalar(byte_state,byte_input,side,iterations);
        const std::vector<P4> preferred=run_bits_optimized_anf(state,input,side,iterations,masks);
        for(int tile=0;tile<tile_count;++tile) if(dec(preferred[tile])!=scalar[tile]) {
            std::cerr<<"Pass48 scalar-oracle mismatch tile="<<tile<<"\n";
            return false;
        }
    }

    auto formula=[&]() {
        return timed48([&](){
            return run_bits_optimized_anf_formula(state,input,side,iterations,masks);
        },expected_checksum,"formula coefficient path");
    };
    auto preferred=[&]() {
        return timed48([&](){
            return run_bits_optimized_anf(state,input,side,iterations,masks);
        },expected_checksum,"preferred residue-table path");
    };

    (void)formula();
    (void)preferred();
    std::vector<double> formula_samples,preferred_samples;
    formula_samples.reserve(repeats);
    preferred_samples.reserve(repeats);
    for(int repeat=0;repeat<repeats;++repeat) {
        if((repeat&1)==0) {
            formula_samples.push_back(formula().ms);
            preferred_samples.push_back(preferred().ms);
        } else {
            preferred_samples.push_back(preferred().ms);
            formula_samples.push_back(formula().ms);
        }
    }

    const double formula_ms=median48(formula_samples);
    const double preferred_ms=median48(preferred_samples);
    const uint64_t nodes=static_cast<uint64_t>(tile_count)*64u;
    // Peak active payload during a recurrence: caller state + input + current copy + next buffer.
    const uint64_t peak_live_bytes=static_cast<uint64_t>(tile_count)*128u;
    const uint64_t state_input_bytes=static_cast<uint64_t>(tile_count)*64u;
    const double peak_mib=static_cast<double>(peak_live_bytes)/(1024.0*1024.0);
    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"topology\":\"heterogeneous_weighted_4d_torus\","
      <<"\"tiles_per_axis\":"<<side
      <<",\"tile_count\":"<<tile_count
      <<",\"nodes\":"<<nodes
      <<",\"iterations\":"<<iterations
      <<",\"exact_match\":true"
      <<",\"state_and_input_payload_bytes\":"<<state_input_bytes
      <<",\"peak_live_buffer_payload_bytes\":"<<peak_live_bytes
      <<",\"peak_live_buffer_payload_mib\":"<<peak_mib
      <<",\"coefficient_table_bytes\":"<<sizeof(COEFF_TABLE47)
      <<",\"formula_ms\":"<<formula_ms
      <<",\"preferred_table_ms\":"<<preferred_ms
      <<",\"formula_over_table\":"<<(preferred_ms>0.0?formula_ms/preferred_ms:0.0)
      <<",\"checksum\":"<<expected_checksum
      <<",\"sink\":"<<sink48<<"}\n";
    return true;
}

int main(int argc,char**argv) {
    int side=38,iterations=4,repeats=3;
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
    try {
        if(!run_case48(side,iterations,repeats)) {
            std::cerr<<"Pass48 configuration or exactness failure\n";
            return 3;
        }
    } catch(const std::exception& error) {
        std::cerr<<"Pass48 failure: "<<error.what()<<"\n";
        return 4;
    }
    return 0;
}
