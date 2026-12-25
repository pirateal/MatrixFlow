// Pass65: include one-time residue-table construction in the break-even comparison.
#define PASS64_NO_MAIN
#include "fp4_weighted_4d_residue_modes.cpp"
#undef PASS64_NO_MAIN

static std::vector<uint8_t> build_residue_table65(int side) {
    const size_t count=static_cast<size_t>(side)*side*side*side;
    std::vector<uint8_t> residues(count);
    for(int a=0;a<side;++a)
        for(int b=0;b<side;++b)
            for(int c=0;c<side;++c)
                for(int d=0;d<side;++d)
                    residues[tile_index(a,b,c,d,side)]=
                        static_cast<uint8_t>((a*3+b*5+c*7+d*11)%15);
    return residues;
}

static double median65(std::vector<double> values) {
    std::sort(values.begin(),values.end());
    return values[values.size()/2];
}

static double table_build_time65(int side,int repeats,uint64_t& sink) {
    std::vector<double> samples;
    samples.reserve(repeats);
    for(int i=0;i<repeats;++i) {
        const auto begin=Clock::now();
        const auto table=build_residue_table65(side);
        const auto end=Clock::now();
        if(table.empty()) throw std::runtime_error("Pass65 empty residue table");
        // Consume every byte after the timed interval so the compiler cannot
        // discard table stores, without charging the checksum to setup time.
        uint64_t hash=0;
        for(uint8_t value:table) hash=hash*131u+value;
        sink^=hash;
        samples.push_back(std::chrono::duration<double,std::milli>(end-begin).count());
    }
    return median65(samples);
}

static double run_kernel_time65(const std::vector<P4>& state,
                                const std::vector<P4>& input,
                                std::vector<P4>& b0,
                                std::vector<P4>& b1,
                                int side,int iterations,
                                const Masks& masks,
                                const std::vector<uint8_t>& residues,
                                bool precomputed,
                                const std::vector<P4>& expected,
                                uint64_t& sink) {
    return measure64(state.data(),input.data(),b0.data(),b1.data(),
                     side,iterations,masks,residues.data(),
                     precomputed,expected,sink);
}

static bool run_case65(int side,int iterations,int repeats) {
    if(side<2||side>32||iterations<1||repeats<3||repeats>15)
        return false;

    const size_t count=static_cast<size_t>(side)*side*side*side;
    std::vector<P4> state(count),input(count),b0(count),b1(count);
    uint64_t seed=0x4d463635d1b54a32ULL;
    for(size_t tile=0;tile<count;++tile) for(int plane=0;plane<4;++plane) {
        seed^=seed>>12;seed^=seed<<25;seed^=seed>>27;
        state[tile][plane]=seed*0x2545F4914F6CDD1DULL;
        seed^=seed>>12;seed^=seed<<25;seed^=seed>>27;
        input[tile][plane]=seed*0x2545F4914F6CDD1DULL;
    }

    init_mul();
    Masks masks;
    const auto expected=run_bits_optimized_anf(state,input,side,iterations,masks);

    if(side==2) {
        std::vector<Grid> byte_state(count),byte_input(count);
        for(size_t tile=0;tile<count;++tile) {
            byte_state[tile]=dec(state[tile]);
            byte_input[tile]=dec(input[tile]);
        }
        const auto scalar=run_scalar(byte_state,byte_input,side,iterations);
        for(size_t tile=0;tile<count;++tile) if(dec(expected[tile])!=scalar[tile]) {
            std::cerr<<"Pass65 scalar oracle mismatch tile "<<tile<<"\n";
            return false;
        }
    }

    uint64_t sink=0;
    const double table_build_ms=table_build_time65(side,repeats,sink);
    const auto residues=build_residue_table65(side);
    if(residues.size()!=count) throw std::runtime_error("Pass65 residue-table size mismatch");

    auto computed=[&]() {
        return run_kernel_time65(state,input,b0,b1,side,iterations,masks,
                                 residues,false,expected,sink);
    };
    auto precomputed=[&]() {
        return run_kernel_time65(state,input,b0,b1,side,iterations,masks,
                                 residues,true,expected,sink);
    };

    // Warm both kernel variants, then alternate timing order.
    (void)computed();
    (void)precomputed();
    std::vector<double> computed_samples,precomputed_samples;
    computed_samples.reserve(repeats);
    precomputed_samples.reserve(repeats);
    for(int r=0;r<repeats;++r) {
        if((r&1)==0) {
            computed_samples.push_back(computed());
            precomputed_samples.push_back(precomputed());
        } else {
            precomputed_samples.push_back(precomputed());
            computed_samples.push_back(computed());
        }
    }
    const double computed_ms=median65(computed_samples);
    const double precomputed_kernel_ms=median65(precomputed_samples);
    const double precomputed_total_ms=table_build_ms+precomputed_kernel_ms;
    const double speedup=computed_ms/precomputed_total_ms;

    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"topology\":\"weighted_heterogeneous_4d_torus\""
      <<",\"tiles_per_axis\":"<<side
      <<",\"nodes\":"<<(count*64)
      <<",\"iterations\":"<<iterations
      <<",\"repeats\":"<<repeats
      <<",\"residue_table_bytes\":"<<residues.size()
      <<",\"table_build_ms\":"<<table_build_ms
      <<",\"computed_kernel_ms\":"<<computed_ms
      <<",\"precomputed_kernel_ms\":"<<precomputed_kernel_ms
      <<",\"precomputed_total_ms\":"<<precomputed_total_ms
      <<",\"end_to_end_speedup_including_build\":"<<speedup
      <<",\"exact_match\":true"
      <<",\"checksum\":"<<checksum64(expected)
      <<",\"sink\":"<<sink<<"}\n";
    return true;
}

int main(int argc,char** argv) {
    int side=8,iterations=2,repeats=3;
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
        if(!run_case65(side,iterations,repeats)) {
            std::cerr<<"Pass65 configuration or exactness failure\n";
            return 3;
        }
    } catch(const std::exception& error) {
        std::cerr<<"Pass65 failure: "<<error.what()<<"\n";
        return 4;
    }
    return 0;
}
