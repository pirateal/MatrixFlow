// Pass51: equal-size contiguous tile ranges with compiler-friendly bounded 4D loops.
#define PASS49_NO_MAIN
#include "fp4_weighted_4d_parallel.cpp"
#undef PASS49_NO_MAIN

static void update_bounded_range51(const std::vector<P4>& current,
                                   const std::vector<P4>& input,
                                   std::vector<P4>& next,
                                   int side,int tile_begin,int tile_end,
                                   const Masks& masks) {
    const int stride_a=side*side*side;
    const int stride_b=side*side;
    const int stride_c=side;
    const int wrap_a=(side-1)*stride_a;
    const int wrap_b=(side-1)*stride_b;
    const int wrap_c=(side-1)*stride_c;
    const int wrap_d=side-1;

    if(tile_begin>=tile_end) return;

    // Decode both interval endpoints once. The inner compute body retains
    // Pass49's nested a/b/c/d iteration rather than incrementing coordinates
    // and testing axis rollover for every tile.
    const int first_a=tile_begin/stride_a;
    int first_remainder=tile_begin-first_a*stride_a;
    const int first_b=first_remainder/stride_b;
    first_remainder-=first_b*stride_b;
    const int first_c=first_remainder/stride_c;
    const int first_d=first_remainder-first_c*stride_c;

    const int last_tile=tile_end-1;
    const int last_a=last_tile/stride_a;
    int last_remainder=last_tile-last_a*stride_a;
    const int last_b=last_remainder/stride_b;
    last_remainder-=last_b*stride_b;
    const int last_c=last_remainder/stride_c;
    const int last_d=last_remainder-last_c*stride_c;

    for(int a=first_a;a<=last_a;++a) {
        const int b_begin=(a==first_a)?first_b:0;
        const int b_end=(a==last_a)?last_b:side-1;
        for(int b=b_begin;b<=b_end;++b) {
            const int c_begin=(a==first_a&&b==first_b)?first_c:0;
            const int c_end=(a==last_a&&b==last_b)?last_c:side-1;
            for(int c=c_begin;c<=c_end;++c) {
                const int d_begin=(a==first_a&&b==first_b&&c==first_c)
                    ?first_d:0;
                const int d_end=(a==last_a&&b==last_b&&c==last_c)
                    ?last_d:side-1;
                for(int d=d_begin;d<=d_end;++d) {
                    const int tile=((a*side+b)*side+c)*side+d;
                    const int residue=(a*3+b*5+c*7+d*11)%15;
                    const int neighbours[8]={
                        tile+(a==0?wrap_a:-stride_a),
                        tile+(a+1==side?-wrap_a:stride_a),
                        tile+(b==0?wrap_b:-stride_b),
                        tile+(b+1==side?-wrap_b:stride_b),
                        tile+(c==0?wrap_c:-stride_c),
                        tile+(c+1==side?-wrap_c:stride_c),
                        tile+(d==0?wrap_d:-1),
                        tile+(d+1==side?-wrap_d:1)
                    };
                    P4 value=pxor(current[tile],input[tile]);
                    for(int dir=0;dir<8;++dir) {
                        const int axis=dir/2;
                        const int extent=EXT[axis];
                        const int stride=STR[axis];
                        P4 term{};
                        for(int bit=0;bit<4;++bit) {
                            const U64 shifted=(dir&1)
                                ?plus_axis(current[tile][bit],current[neighbours[dir]][bit],
                                           masks.first[axis],stride,extent)
                                :minus_axis(current[tile][bit],current[neighbours[dir]][bit],
                                            masks.last[axis],stride,extent);
                            term[bit]=shifted;
                        }
                        value=pxor(value,mul_const(term,COEFF_TABLE47[residue][dir]));
                    }
                    next[tile]=sbox_anf(value);
                }
            }
        }
    }
}

static std::vector<P4> run_bits_bounded51(const std::vector<P4>& src,
                                          const std::vector<P4>& input,
                                          int side,int iterations,
                                          const Masks& masks,
                                          int requested_workers) {
    if(src.size()!=input.size())
        throw std::runtime_error("Pass51 state/input size mismatch");
    const int tile_count=side*side*side*side;
    const int workers_count=std::max(1,std::min(requested_workers,tile_count));
    if(workers_count<=1)
        return run_bits_optimized_anf(src,input,side,iterations,masks);

    std::vector<P4> current=src;
    std::vector<P4> next(src.size());
    std::mutex mutex;
    std::condition_variable start_cv;
    std::condition_variable done_cv;
    unsigned generation=0;
    int remaining=0;
    bool stopping=false;
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(workers_count));

    try {
        for(int worker_id=0;worker_id<workers_count;++worker_id) {
            const int tile_begin=worker_id*tile_count/workers_count;
            const int tile_end=(worker_id+1)*tile_count/workers_count;
            workers.emplace_back([&,tile_begin,tile_end]() {
                unsigned observed_generation=0;
                std::unique_lock<std::mutex> lock(mutex);
                while(true) {
                    start_cv.wait(lock,[&]() {
                        return stopping||generation!=observed_generation;
                    });
                    if(stopping) return;
                    observed_generation=generation;
                    lock.unlock();

                    update_bounded_range51(current,input,next,side,
                                           tile_begin,tile_end,masks);

                    lock.lock();
                    --remaining;
                    if(remaining==0) done_cv.notify_one();
                }
            });
        }
    } catch(...) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping=true;
            ++generation;
        }
        start_cv.notify_all();
        for(auto& worker:workers) if(worker.joinable()) worker.join();
        throw;
    }

    for(int step=0;step<iterations;++step) {
        std::unique_lock<std::mutex> lock(mutex);
        remaining=workers_count;
        ++generation;
        start_cv.notify_all();
        done_cv.wait(lock,[&]() { return remaining==0; });
        current.swap(next);
    }

    {
        std::lock_guard<std::mutex> lock(mutex);
        stopping=true;
        ++generation;
    }
    start_cv.notify_all();
    for(auto& worker:workers) worker.join();
    return current;
}

static double median51(std::vector<double> samples) {
    std::sort(samples.begin(),samples.end());
    return samples[samples.size()/2];
}
static uint64_t sink51=0;

template<typename Function>
static double timed51(Function&& fn,const std::vector<P4>& expected,
                      const char* label) {
    const auto begin=Clock::now();
    const std::vector<P4> output=fn();
    const auto end=Clock::now();
    if(output!=expected)
        throw std::runtime_error(std::string("Pass51 output mismatch: ")+label);
    sink51^=checksum49(output);
    return std::chrono::duration<double,std::milli>(end-begin).count();
}

static bool run_case51(int side,int iterations,int repeats,int requested_workers) {
    if(side<2||side>32||iterations<1||repeats<3||repeats>15||
       requested_workers<1||requested_workers>32) return false;

    const int tile_count=side*side*side*side;
    std::vector<P4> state(tile_count),input(tile_count);
    uint64_t seed=0x4d463531d1b54a32ULL;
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
    const std::vector<P4> axis=
        run_bits_parallel49(state,input,side,iterations,masks,requested_workers);
    const std::vector<P4> bounded=
        run_bits_bounded51(state,input,side,iterations,masks,requested_workers);
    if(axis!=expected||bounded!=expected) {
        std::cerr<<"Pass51 exactness mismatch side="<<side
                 <<" workers="<<requested_workers<<"\n";
        return false;
    }

    if(side==2) {
        std::vector<Grid> byte_state(tile_count),byte_input(tile_count);
        for(int tile=0;tile<tile_count;++tile) {
            byte_state[tile]=dec(state[tile]);
            byte_input[tile]=dec(input[tile]);
        }
        const std::vector<Grid> scalar=run_scalar(byte_state,byte_input,side,iterations);
        for(int tile=0;tile<tile_count;++tile) if(dec(bounded[tile])!=scalar[tile]) {
            std::cerr<<"Pass51 scalar oracle mismatch tile="<<tile<<"\n";
            return false;
        }
    }

    auto serial_sample=[&]() {
        return timed51([&]() {
            return run_bits_optimized_anf(state,input,side,iterations,masks);
        },expected,"serial ANF");
    };
    auto axis_sample=[&]() {
        return timed51([&]() {
            return run_bits_parallel49(state,input,side,iterations,masks,requested_workers);
        },expected,"Pass49 outer-axis");
    };
    auto bounded_sample=[&]() {
        return timed51([&]() {
            return run_bits_bounded51(state,input,side,iterations,masks,requested_workers);
        },expected,"Pass51 bounded contiguous");
    };

    (void)serial_sample();
    (void)axis_sample();
    (void)bounded_sample();
    std::vector<double> serial_times,axis_times,bounded_times;
    serial_times.reserve(repeats);
    axis_times.reserve(repeats);
    bounded_times.reserve(repeats);
    for(int repeat=0;repeat<repeats;++repeat) {
        if(repeat%3==0) {
            serial_times.push_back(serial_sample());
            axis_times.push_back(axis_sample());
            bounded_times.push_back(bounded_sample());
        } else if(repeat%3==1) {
            axis_times.push_back(axis_sample());
            bounded_times.push_back(bounded_sample());
            serial_times.push_back(serial_sample());
        } else {
            bounded_times.push_back(bounded_sample());
            serial_times.push_back(serial_sample());
            axis_times.push_back(axis_sample());
        }
    }
    const double serial_ms=median51(serial_times);
    const double axis_ms=median51(axis_times);
    const double bounded_ms=median51(bounded_times);
    const int axis_workers=std::max(1,std::min(requested_workers,side));
    const int bounded_workers=std::max(1,std::min(requested_workers,tile_count));
    const uint64_t nodes=static_cast<uint64_t>(tile_count)*64u;
    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"topology\":\"heterogeneous_weighted_4d_torus\""
      <<",\"tiles_per_axis\":"<<side
      <<",\"nodes\":"<<nodes
      <<",\"iterations\":"<<iterations
      <<",\"requested_workers\":"<<requested_workers
      <<",\"axis_effective_workers\":"<<axis_workers
      <<",\"bounded_effective_workers\":"<<bounded_workers
      <<",\"hardware_concurrency\":"<<std::thread::hardware_concurrency()
      <<",\"exact_match\":true"
      <<",\"serial_ms\":"<<serial_ms
      <<",\"axis_partition_ms\":"<<axis_ms
      <<",\"bounded_partition_ms\":"<<bounded_ms
      <<",\"axis_speedup\":"<<(axis_ms>0.0?serial_ms/axis_ms:0.0)
      <<",\"bounded_speedup\":"<<(bounded_ms>0.0?serial_ms/bounded_ms:0.0)
      <<",\"bounded_over_axis\":"<<(bounded_ms>0.0?axis_ms/bounded_ms:0.0)
      <<",\"coefficient_table_bytes\":"<<sizeof(COEFF_TABLE47)
      <<",\"checksum\":"<<checksum49(expected)
      <<",\"sink\":"<<sink51<<"}\n";
    return true;
}

#ifndef PASS51_NO_MAIN
int main(int argc,char** argv) {
    int side=16,iterations=4,repeats=5,workers=4;
    bool smoke=false;
    for(int i=1;i<argc;++i) {
        const std::string arg=argv[i];
        if(arg=="--smoke") smoke=true;
        else if(arg=="--tiles"&&i+1<argc) side=std::atoi(argv[++i]);
        else if(arg=="--iterations"&&i+1<argc) iterations=std::atoi(argv[++i]);
        else if(arg=="--repeats"&&i+1<argc) repeats=std::atoi(argv[++i]);
        else if(arg=="--threads"&&i+1<argc) workers=std::atoi(argv[++i]);
        else {std::cerr<<"Unknown or incomplete argument: "<<arg<<"\n";return 2;}
    }
    if(smoke){side=2;iterations=2;repeats=3;workers=4;}
    try {
        if(!run_case51(side,iterations,repeats,workers)) {
            std::cerr<<"Pass51 configuration or exactness failure\n";
            return 3;
        }
    } catch(const std::exception& error) {
        std::cerr<<"Pass51 failure: "<<error.what()<<"\n";
        return 4;
    }
    return 0;
}
#endif // PASS51_NO_MAIN
