// Pass47: precomputed local coefficient schedule versus formula-driven Pass44 kernel.
#define main pass47_mesh_reference_main
#include "fp4_weighted_4d_mesh.cpp"
#undef main

#include <stdexcept>

static uint64_t checksum47(const std::vector<P4>& values) {
    uint64_t sum=0x9e3779b97f4a7c15ULL;
    for(const P4& tile:values) for(int bit=0;bit<4;++bit)
        sum^=tile[bit]+0x9e3779b97f4a7c15ULL+(sum<<6)+(sum>>2);
    return sum;
}
static double median47(std::vector<double> samples) {
    std::sort(samples.begin(),samples.end());
    return samples[samples.size()/2];
}
static uint64_t sink47=0;

template<typename Function>
static double timed47(Function&& fn,const std::vector<P4>& expected,const char* label) {
    const auto begin=Clock::now();
    const std::vector<P4> output=fn();
    const auto end=Clock::now();
    if(output!=expected) throw std::runtime_error(std::string("Pass47 output mismatch: ")+label);
    sink47^=checksum47(output);
    return std::chrono::duration<double,std::milli>(end-begin).count();
}

static bool test_coefficients47() {
    for(int residue=0;residue<15;++residue) {
        for(int dir=0;dir<8;++dir) {
            const uint8_t actual=COEFF_TABLE47[residue][dir];
            const uint8_t expected=static_cast<uint8_t>(1+((residue+dir*2)%15));
            if(actual!=expected||actual<1||actual>15) {
                std::cerr<<"Pass47 coefficient mismatch residue="<<residue<<" dir="<<dir<<"\n";
                return false;
            }
        }
    }
    // Verify the residue reduction against the original four-coordinate formula
    // over a larger coordinate domain than the benchmark's tested tile grids.
    for(int a=0;a<32;++a)for(int b=0;b<32;++b)
    for(int c=0;c<32;++c)for(int d=0;d<32;++d)for(int dir=0;dir<8;++dir) {
        const int residue=(a*3+b*5+c*7+d*11)%15;
        if(COEFF_TABLE47[residue][dir]!=coefficient(a,b,c,d,dir)) {
            std::cerr<<"Pass47 coordinate reduction mismatch\n";
            return false;
        }
    }
    return true;
}

static bool run_case47(int side,int iterations,int repeats) {
    if(side<2||side>32||iterations<1||repeats<3||repeats>51) return false;
    const int tile_count=side*side*side*side;
    std::vector<Grid> byte_state(tile_count),byte_input(tile_count);
    uint32_t seed=0x4d463432u;
    for(int tile=0;tile<tile_count;++tile) for(int node=0;node<64;++node) {
        seed=seed*1664525u+1013904223u;byte_state[tile][node]=static_cast<uint8_t>((seed>>24)&15u);
        seed=seed*1664525u+1013904223u;byte_input[tile][node]=static_cast<uint8_t>((seed>>24)&15u);
    }
    init_mul();
    Masks masks;
    std::vector<P4> packed_state(tile_count),packed_input(tile_count);
    for(int tile=0;tile<tile_count;++tile) {
        packed_state[tile]=enc(byte_state[tile]);
        packed_input[tile]=enc(byte_input[tile]);
    }

    const std::vector<P4> expected=
        run_bits_optimized_anf_formula(packed_state,packed_input,side,iterations,masks);
    const std::vector<P4> table_output=
        run_bits_optimized_anf_coeff_table(packed_state,packed_input,side,iterations,masks);
    if(table_output!=expected) {
        std::cerr<<"Pass47 coefficient-table lattice mismatch side="<<side<<"\n";
        return false;
    }
    if(side==2) {
        const std::vector<Grid> scalar=run_scalar(byte_state,byte_input,side,iterations);
        for(int tile=0;tile<tile_count;++tile) if(dec(table_output[tile])!=scalar[tile]) {
            std::cerr<<"Pass47 scalar-oracle mismatch tile="<<tile<<"\n";
            return false;
        }
    }

    auto formula=[&]() {
        return timed47([&](){
            return run_bits_optimized_anf_formula(packed_state,packed_input,side,iterations,masks);
        },expected,"formula coefficients");
    };
    auto precomputed=[&]() {
        return timed47([&](){
            return run_bits_optimized_anf_coeff_table(packed_state,packed_input,side,iterations,masks);
        },expected,"precomputed coefficient table");
    };
    (void)formula();(void)precomputed();
    std::vector<double> formula_samples,table_samples;
    formula_samples.reserve(repeats);table_samples.reserve(repeats);
    for(int repeat=0;repeat<repeats;++repeat) {
        if((repeat&1)==0) {
            formula_samples.push_back(formula());
            table_samples.push_back(precomputed());
        } else {
            table_samples.push_back(precomputed());
            formula_samples.push_back(formula());
        }
    }
    const double base=median47(formula_samples);
    const double candidate=median47(table_samples);
    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"topology\":\"heterogeneous_weighted_4d_torus\","
      <<"\"tiles_per_axis\":"<<side
      <<",\"nodes\":"<<(static_cast<uint64_t>(tile_count)*64u)
      <<",\"iterations\":"<<iterations
      <<",\"exact_match\":true"
      <<",\"formula_coefficients_ms\":"<<base
      <<",\"precomputed_coefficients_ms\":"<<candidate
      <<",\"formula_over_precomputed\":"<<(candidate>0.0?base/candidate:0.0)
      <<",\"coefficient_table_bytes\":"<<sizeof(COEFF_TABLE47)
      <<",\"coefficient_table_exact\":true"
      <<",\"checksum\":"<<checksum47(expected)
      <<",\"sink\":"<<sink47<<"}\n";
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
    try {
        if(!test_coefficients47()) return 3;
        if(!run_case47(side,iterations,repeats)) return 4;
    } catch(const std::exception& error) {
        std::cerr<<"Pass47 failure: "<<error.what()<<"\n";
        return 5;
    }
    return 0;
}
