// Pass49: multi-core weighted 4D lattice using the promoted Pass47/Pass44 kernel.
#define main pass49_mesh_reference_main
#include "fp4_weighted_4d_mesh.cpp"
#undef main

#include <condition_variable>
#include <mutex>
#include <thread>
#include <stdexcept>

static void update_range49(const std::vector<P4>& current,
                           const std::vector<P4>& input,
                           std::vector<P4>& next,
                           int side, int a_begin, int a_end,
                           const Masks& masks) {
    const int stride_a=side*side*side;
    const int stride_b=side*side;
    const int stride_c=side;
    const int wrap_a=(side-1)*stride_a;
    const int wrap_b=(side-1)*stride_b;
    const int wrap_c=(side-1)*stride_c;
    const int wrap_d=side-1;

    for(int a=a_begin;a<a_end;++a) {
        for(int b=0;b<side;++b) {
            for(int c=0;c<side;++c) {
                for(int d=0;d<side;++d) {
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

// A small persistent worker group is created once per lattice invocation.
// Workers wait between iterations; no thread creation occurs in the timed timestep loop.
static std::vector<P4> run_bits_parallel49(const std::vector<P4>& src,
                                           const std::vector<P4>& input,
                                           int side,int iterations,
                                           const Masks& masks,
                                           int requested_workers) {
    const int workers_count=std::max(1,std::min(requested_workers,side));
    if(workers_count<=1)
        return run_bits_optimized_anf(src,input,side,iterations,masks);

    if(src.size()!=input.size())
        throw std::runtime_error("Pass49 state/input size mismatch");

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

    for(int worker_id=0;worker_id<workers_count;++worker_id) {
        workers.emplace_back([&,worker_id]() {
            unsigned observed_generation=0;
            std::unique_lock<std::mutex> lock(mutex);
            while(true) {
                start_cv.wait(lock,[&]() {
                    return stopping || generation!=observed_generation;
                });
                if(stopping) return;
                observed_generation=generation;
                const int a_begin=worker_id*side/workers_count;
                const int a_end=(worker_id+1)*side/workers_count;
                lock.unlock();

                update_range49(current,input,next,side,a_begin,a_end,masks);

                lock.lock();
                --remaining;
                if(remaining==0) done_cv.notify_one();
            }
        });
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

static uint64_t checksum49(const std::vector<P4>& values) {
    uint64_t sum=0x9e3779b97f4a7c15ULL;
    for(const P4& tile:values) for(int bit=0;bit<4;++bit)
        sum^=tile[bit]+0x9e3779b97f4a7c15ULL+(sum<<6)+(sum>>2);
    return sum;
}

static double median49(std::vector<double> samples) {
    std::sort(samples.begin(),samples.end());
    return samples[samples.size()/2];
}

static uint64_t sink49=0;

template<typename Function>
static double timed49(Function&& fn,const std::vector<P4>& expected,const char* label) {
    const auto begin=Clock::now();
    const std::vector<P4> output=fn();
    const auto end=Clock::now();
    if(output!=expected)
        throw std::runtime_error(std::string("Pass49 output mismatch: ")+label);
    sink49^=checksum49(output);
    return std::chrono::duration<double,std::milli>(end-begin).count();
}

static bool run_case49(int side,int iterations,int repeats,int requested_workers) {
    if(side<2||side>32||iterations<1||repeats<3||repeats>15||
       requested_workers<1||requested_workers>32) return false;

    const int tile_count=side*side*side*side;
    std::vector<P4> state(tile_count),input(tile_count);
    uint64_t seed=0x4d463439d1b54a32ULL;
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
    const std::vector<P4> parallel=
        run_bits_parallel49(state,input,side,iterations,masks,requested_workers);
    if(parallel!=expected) {
        std::cerr<<"Pass49 parallel output mismatch side="<<side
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
        for(int tile=0;tile<tile_count;++tile) if(dec(parallel[tile])!=scalar[tile]) {
            std::cerr<<"Pass49 scalar oracle mismatch tile="<<tile<<"\n";
            return false;
        }
    }

    auto one_thread=[&]() {
        return timed49([&]() {
            return run_bits_optimized_anf(state,input,side,iterations,masks);
        },expected,"single-thread ANF");
    };
    auto parallel_sample=[&]() {
        return timed49([&]() {
            return run_bits_parallel49(state,input,side,iterations,masks,requested_workers);
        },expected,"parallel ANF");
    };

    (void)one_thread();
    (void)parallel_sample();
    std::vector<double> base_samples,candidate_samples;
    base_samples.reserve(repeats);
    candidate_samples.reserve(repeats);
    for(int repeat=0;repeat<repeats;++repeat) {
        if((repeat&1)==0) {
            base_samples.push_back(one_thread());
            candidate_samples.push_back(parallel_sample());
        } else {
            candidate_samples.push_back(parallel_sample());
            base_samples.push_back(one_thread());
        }
    }
    const double base=median49(base_samples);
    const double candidate=median49(candidate_samples);
    const int effective_workers=std::max(1,std::min(requested_workers,side));
    const uint64_t nodes=static_cast<uint64_t>(tile_count)*64u;
    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"topology\":\"heterogeneous_weighted_4d_torus\","
      <<"\"tiles_per_axis\":"<<side
      <<",\"nodes\":"<<nodes
      <<",\"iterations\":"<<iterations
      <<",\"requested_workers\":"<<requested_workers
      <<",\"effective_workers\":"<<effective_workers
      <<",\"hardware_concurrency\":"<<std::thread::hardware_concurrency()
      <<",\"exact_match\":true"
      <<",\"single_thread_ms\":"<<base
      <<",\"parallel_ms\":"<<candidate
      <<",\"speedup_vs_single_thread\":"<<(candidate>0.0?base/candidate:0.0)
      <<",\"coefficient_table_bytes\":"<<sizeof(COEFF_TABLE47)
      <<",\"checksum\":"<<checksum49(expected)
      <<",\"sink\":"<<sink49<<"}\n";
    return true;
}

#ifndef PASS49_NO_MAIN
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
    if(smoke){side=2;iterations=2;repeats=3;workers=2;}
    try {
        if(!run_case49(side,iterations,repeats,workers)) {
            std::cerr<<"Pass49 configuration or exactness failure\n";
            return 3;
        }
    } catch(const std::exception& error) {
        std::cerr<<"Pass49 failure: "<<error.what()<<"\n";
        return 4;
    }
    return 0;
}
#endif // PASS49_NO_MAIN
