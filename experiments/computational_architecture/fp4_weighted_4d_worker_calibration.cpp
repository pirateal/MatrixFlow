// Pass52: per-lattice-size worker calibration for the Pass51 bounded 4D kernel.
#define PASS51_NO_MAIN
#include "fp4_weighted_4d_bounded_partition.cpp"
#undef PASS51_NO_MAIN

static constexpr int WORKER_OPTIONS52[]={1,2,4,6,8,12};
static constexpr double MINIMUM_GAIN52=1.05;
static uint64_t sink52=0;

static double median52(std::vector<double> values) {
    std::sort(values.begin(),values.end());
    return values[values.size()/2];
}

template<typename Function>
static double timed52(Function&& fn,const std::vector<P4>& expected,
                      const char* label) {
    const auto begin=Clock::now();
    const std::vector<P4> output=fn();
    const auto end=Clock::now();
    if(output!=expected)
        throw std::runtime_error(std::string("Pass52 output mismatch: ")+label);
    sink52^=checksum49(output);
    return std::chrono::duration<double,std::milli>(end-begin).count();
}

static bool run_case52(int side,int iterations,int repeats) {
    if(side<2||side>32||iterations<1||repeats<3||repeats>15) return false;

    const int tile_count=side*side*side*side;
    std::vector<P4> state(tile_count),input(tile_count);
    uint64_t seed=0x4d463532d1b54a32ULL;
    for(int tile=0;tile<tile_count;++tile) for(int plane=0;plane<4;++plane) {
        seed^=seed>>12;seed^=seed<<25;seed^=seed>>27;
        state[tile][plane]=seed*0x2545F4914F6CDD1DULL;
        seed^=seed>>12;seed^=seed<<25;seed^=seed>>27;
        input[tile][plane]=seed*0x2545F4914F6CDD1DULL;
    }
    init_mul();
    Masks masks;
    const std::vector<P4> expected=
        run_bits_optimized_anf(state,input,side,iterations,masks);

    if(side==2) {
        std::vector<Grid> byte_state(tile_count),byte_input(tile_count);
        for(int tile=0;tile<tile_count;++tile) {
            byte_state[tile]=dec(state[tile]);
            byte_input[tile]=dec(input[tile]);
        }
        const std::vector<Grid> scalar=run_scalar(byte_state,byte_input,side,iterations);
        for(int tile=0;tile<tile_count;++tile) if(dec(expected[tile])!=scalar[tile]) {
            std::cerr<<"Pass52 serial scalar oracle mismatch tile="<<tile<<"\n";
            return false;
        }
    }

    constexpr int count=static_cast<int>(sizeof(WORKER_OPTIONS52)/sizeof(WORKER_OPTIONS52[0]));
    std::vector<std::vector<double>> samples(count);
    for(auto& v:samples) v.reserve(repeats);

    auto measure=[&](int option_index) {
        const int requested=WORKER_OPTIONS52[option_index];
        return timed52([&]() {
            return run_bits_bounded51(state,input,side,iterations,masks,requested);
        },expected,"bounded worker candidate");
    };

    // Warm every candidate once before collecting measurements.
    for(int i=0;i<count;++i) (void)measure(i);

    // Rotate candidate order each repetition to reduce fixed order/thermal bias.
    for(int repeat=0;repeat<repeats;++repeat) {
        for(int offset=0;offset<count;++offset) {
            const int index=(offset+repeat)%count;
            samples[index].push_back(measure(index));
        }
    }

    std::vector<double> medians(count);
    for(int i=0;i<count;++i) medians[i]=median52(samples[i]);
    const double serial_ms=medians[0];

    // Report the raw fastest result, but never recommend oversubscription.
    // Candidates above hardware_concurrency remain useful diagnostic samples.
    const int raw_best_index=static_cast<int>(
        std::min_element(medians.begin(),medians.end())-medians.begin());
    const unsigned int reported_logical=std::thread::hardware_concurrency();
    const int worker_limit=static_cast<int>(reported_logical?reported_logical:1u);

    int best_index=0; // Worker option 1 is always eligible.
    for(int i=1;i<count;++i) {
        if(WORKER_OPTIONS52[i]<=worker_limit && medians[i]<medians[best_index])
            best_index=i;
    }
    const double best_speedup=serial_ms/medians[best_index];
    const double raw_best_speedup=serial_ms/medians[raw_best_index];
    const int recommended_workers=(best_speedup>=MINIMUM_GAIN52)
        ?WORKER_OPTIONS52[best_index]:1;

    const uint64_t checksum=checksum49(expected);
    for(int i=0;i<count;++i) {
        const int requested=WORKER_OPTIONS52[i];
        const int effective=std::max(1,std::min(requested,tile_count));
        const double speedup=serial_ms/medians[i];
        std::cout<<std::fixed<<std::setprecision(6)
          <<"{\"record\":\"worker_measurement\""
          <<",\"tiles_per_axis\":"<<side
          <<",\"nodes\":"<<(static_cast<uint64_t>(tile_count)*64u)
          <<",\"iterations\":"<<iterations
          <<",\"repeats\":"<<repeats
          <<",\"requested_workers\":"<<requested
          <<",\"effective_workers\":"<<effective
          <<",\"available_logical_processors\":"<<std::thread::hardware_concurrency()
          <<",\"median_ms\":"<<medians[i]
          <<",\"serial_ms\":"<<serial_ms
          <<",\"speedup_vs_serial\":"<<speedup
          <<",\"exact_match\":true"
          <<",\"coefficient_table_bytes\":"<<sizeof(COEFF_TABLE47)
          <<",\"checksum\":"<<checksum
          <<",\"sink\":"<<sink52<<"}\n";
    }

    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"record\":\"worker_recommendation\""
      <<",\"tiles_per_axis\":"<<side
      <<",\"available_logical_processors\":"<<std::thread::hardware_concurrency()
      <<",\"recommended_workers\":"<<recommended_workers
      <<",\"best_measured_workers\":"<<WORKER_OPTIONS52[best_index]
      <<",\"worker_limit_from_logical_processors\":"<<worker_limit
      <<",\"best_speedup_vs_serial\":"<<best_speedup
      <<",\"raw_fastest_workers_including_oversubscription\":"<<WORKER_OPTIONS52[raw_best_index]
      <<",\"raw_fastest_speedup_including_oversubscription\":"<<raw_best_speedup
      <<",\"minimum_gain_threshold\":"<<MINIMUM_GAIN52
      <<",\"serial_ms\":"<<serial_ms
      <<",\"exact_match\":true"
      <<",\"coefficient_table_bytes\":"<<sizeof(COEFF_TABLE47)
      <<",\"checksum\":"<<checksum<<"}\n";
    return true;
}

int main(int argc,char** argv) {
    int side=16,iterations=4,repeats=5;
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
        if(!run_case52(side,iterations,repeats)) {
            std::cerr<<"Pass52 configuration or exactness failure\n";
            return 3;
        }
    } catch(const std::exception& error) {
        std::cerr<<"Pass52 failure: "<<error.what()<<"\n";
        return 4;
    }
    return 0;
}
