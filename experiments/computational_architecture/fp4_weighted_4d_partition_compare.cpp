// Pass50: compare outer-axis slice partitioning with balanced contiguous tile ranges.
#define main pass49_embedded_main
#include "fp4_weighted_4d_parallel.cpp"
#undef main

static void update_flat_range50(const std::vector<P4>& current,
                               const std::vector<P4>& input,
                               std::vector<P4>& next,
                               int side, int tile_begin, int tile_end,
                               const Masks& masks) {
    const int stride_a=side*side*side;
    const int stride_b=side*side;
    const int stride_c=side;
    const int wrap_a=(side-1)*stride_a;
    const int wrap_b=(side-1)*stride_b;
    const int wrap_c=(side-1)*stride_c;
    const int wrap_d=side-1;

    // Decode a worker's first tile once, then advance coordinates incrementally.
    int a=tile_begin/stride_a;
    int remainder=tile_begin-a*stride_a;
    int b=remainder/stride_b;
    remainder-=b*stride_b;
    int c=remainder/stride_c;
    int d=remainder-c*stride_c;

    for(int tile=tile_begin;tile<tile_end;++tile) {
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

        if(++d==side) {
            d=0;
            if(++c==side) {
                c=0;
                if(++b==side) {
                    b=0;
                    ++a;
                }
            }
        }
    }
}

// Unlike Pass49, this partitions the complete row-major tile interval evenly.
// Each worker writes [begin,end), so there are no overlapping writes.
static std::vector<P4> run_bits_flat50(const std::vector<P4>& src,
                                       const std::vector<P4>& input,
                                       int side,int iterations,
                                       const Masks& masks,
                                       int requested_workers) {
    if(src.size()!=input.size())
        throw std::runtime_error("Pass50 state/input size mismatch");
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
                        return stopping || generation!=observed_generation;
                    });
                    if(stopping) return;
                    observed_generation=generation;
                    lock.unlock();

                    update_flat_range50(current,input,next,side,
                                        tile_begin,tile_end,masks);

                    lock.lock();
                    --remaining;
                    if(remaining==0) done_cv.notify_one();
                }
            });
        }
    } catch(...) {
        // If thread creation fails part-way through, wake and join every thread
        // already created rather than destroying a joinable std::thread.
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

static double median50(std::vector<double> samples) {
    std::sort(samples.begin(),samples.end());
    return samples[samples.size()/2];
}
static uint64_t sink50=0;

template<typename Function>
static double timed50(Function&& fn,const std::vector<P4>& expected,
                      const char* label) {
    const auto begin=Clock::now();
    const std::vector<P4> output=fn();
    const auto end=Clock::now();
    if(output!=expected)
        throw std::runtime_error(std::string("Pass50 output mismatch: ")+label);
    sink50^=checksum49(output);
    return std::chrono::duration<double,std::milli>(end-begin).count();
}

static bool run_case50(int side,int iterations,int repeats,int requested_workers) {
    if(side<2||side>32||iterations<1||repeats<3||repeats>15||
       requested_workers<1||requested_workers>32) return false;

    const int tile_count=side*side*side*side;
    std::vector<P4> state(tile_count),input(tile_count);
    uint64_t seed=0x4d463530d1b54a32ULL;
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
    const std::vector<P4> flat=
        run_bits_flat50(state,input,side,iterations,masks,requested_workers);
    if(axis!=expected||flat!=expected) {
        std::cerr<<"Pass50 exactness mismatch side="<<side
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
        for(int tile=0;tile<tile_count;++tile) if(dec(flat[tile])!=scalar[tile]) {
            std::cerr<<"Pass50 scalar oracle mismatch tile="<<tile<<"\n";
            return false;
        }
    }

    auto serial_sample=[&]() {
        return timed50([&]() {
            return run_bits_optimized_anf(state,input,side,iterations,masks);
        },expected,"serial ANF");
    };
    auto axis_sample=[&]() {
        return timed50([&]() {
            return run_bits_parallel49(state,input,side,iterations,masks,requested_workers);
        },expected,"outer-axis partition");
    };
    auto flat_sample=[&]() {
        return timed50([&]() {
            return run_bits_flat50(state,input,side,iterations,masks,requested_workers);
        },expected,"balanced contiguous partition");
    };

    (void)serial_sample();
    (void)axis_sample();
    (void)flat_sample();
    std::vector<double> serial_times,axis_times,flat_times;
    serial_times.reserve(repeats);
    axis_times.reserve(repeats);
    flat_times.reserve(repeats);
    for(int repeat=0;repeat<repeats;++repeat) {
        // Rotate measurement order to reduce systematic order/thermal bias.
        if(repeat%3==0) {
            serial_times.push_back(serial_sample());
            axis_times.push_back(axis_sample());
            flat_times.push_back(flat_sample());
        } else if(repeat%3==1) {
            axis_times.push_back(axis_sample());
            flat_times.push_back(flat_sample());
            serial_times.push_back(serial_sample());
        } else {
            flat_times.push_back(flat_sample());
            serial_times.push_back(serial_sample());
            axis_times.push_back(axis_sample());
        }
    }
    const double serial_ms=median50(serial_times);
    const double axis_ms=median50(axis_times);
    const double flat_ms=median50(flat_times);
    const int axis_workers=std::max(1,std::min(requested_workers,side));
    const int flat_workers=std::max(1,std::min(requested_workers,tile_count));
    const uint64_t nodes=static_cast<uint64_t>(tile_count)*64u;
    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"topology\":\"heterogeneous_weighted_4d_torus\""
      <<",\"tiles_per_axis\":"<<side
      <<",\"nodes\":"<<nodes
      <<",\"iterations\":"<<iterations
      <<",\"requested_workers\":"<<requested_workers
      <<",\"axis_effective_workers\":"<<axis_workers
      <<",\"flat_effective_workers\":"<<flat_workers
      <<",\"hardware_concurrency\":"<<std::thread::hardware_concurrency()
      <<",\"exact_match\":true"
      <<",\"serial_ms\":"<<serial_ms
      <<",\"axis_partition_ms\":"<<axis_ms
      <<",\"flat_partition_ms\":"<<flat_ms
      <<",\"axis_speedup\":"<<(axis_ms>0.0?serial_ms/axis_ms:0.0)
      <<",\"flat_speedup\":"<<(flat_ms>0.0?serial_ms/flat_ms:0.0)
      <<",\"flat_over_axis\":"<<(flat_ms>0.0?axis_ms/flat_ms:0.0)
      <<",\"coefficient_table_bytes\":"<<sizeof(COEFF_TABLE47)
      <<",\"checksum\":"<<checksum49(expected)
      <<",\"sink\":"<<sink50<<"}\n";
    return true;
}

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
        if(!run_case50(side,iterations,repeats,workers)) {
            std::cerr<<"Pass50 configuration or exactness failure\n";
            return 3;
        }
    } catch(const std::exception& error) {
        std::cerr<<"Pass50 failure: "<<error.what()<<"\n";
        return 4;
    }
    return 0;
}
