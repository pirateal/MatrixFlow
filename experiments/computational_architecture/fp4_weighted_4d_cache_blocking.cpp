// Pass53: cache-block traversal experiment for the weighted heterogeneous 4D FP4 lattice.
#define PASS51_NO_MAIN
#include "fp4_weighted_4d_bounded_partition.cpp"
#undef PASS51_NO_MAIN

static void update_blocked53(const std::vector<P4>& current,
                             const std::vector<P4>& input,
                             std::vector<P4>& next,
                             int side,int b_block,int c_block,
                             const Masks& masks) {
    const int stride_a=side*side*side;
    const int stride_b=side*side;
    const int stride_c=side;
    const int wrap_a=(side-1)*stride_a;
    const int wrap_b=(side-1)*stride_b;
    const int wrap_c=(side-1)*stride_c;
    const int wrap_d=side-1;

    // Keep d as the contiguous innermost run. Visit small b/c blocks together
    // to test reuse of adjacent row and plane neighbours.
    for(int a=0;a<side;++a) {
        for(int b0=0;b0<side;b0+=b_block) {
            const int b_limit=std::min(side,b0+b_block);
            for(int c0=0;c0<side;c0+=c_block) {
                const int c_limit=std::min(side,c0+c_block);
                for(int b=b0;b<b_limit;++b) {
                    for(int c=c0;c<c_limit;++c) {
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
    }
}

static std::vector<P4> run_blocked53(const std::vector<P4>& src,
                                     const std::vector<P4>& input,
                                     int side,int iterations,
                                     const Masks& masks,
                                     int b_block,int c_block) {
    if(src.size()!=input.size())
        throw std::runtime_error("Pass53 state/input size mismatch");
    if(side<2||b_block<1||c_block<1)
        throw std::runtime_error("Pass53 invalid lattice/block size");
    std::vector<P4> current=src;
    std::vector<P4> next(src.size());
    for(int step=0;step<iterations;++step) {
        update_blocked53(current,input,next,side,b_block,c_block,masks);
        current.swap(next);
    }
    return current;
}

static double median53(std::vector<double> samples) {
    std::sort(samples.begin(),samples.end());
    return samples[samples.size()/2];
}

static uint64_t sink53=0;
template<typename Function>
static double timed53(Function&& fn,const std::vector<P4>& expected,
                      const char* label) {
    const auto begin=Clock::now();
    const std::vector<P4> output=fn();
    const auto end=Clock::now();
    if(output!=expected)
        throw std::runtime_error(std::string("Pass53 output mismatch: ")+label);
    sink53^=checksum49(output);
    return std::chrono::duration<double,std::milli>(end-begin).count();
}

static bool run_case53(int side,int iterations,int repeats) {
    if(side<2||side>32||iterations<1||repeats<3||repeats>15)
        return false;

    const int tile_count=side*side*side*side;
    std::vector<P4> state(tile_count),input(tile_count);
    uint64_t seed=0x4d463533d1b54a32ULL;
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
            std::cerr<<"Pass53 scalar oracle mismatch tile="<<tile<<"\n";
            return false;
        }
    }

    const int blocks[]={1,2,4,8,16};
    std::vector<double> serial_samples;
    serial_samples.reserve(repeats);
    auto serial_sample=[&]() {
        return timed53([&]() {
            return run_bits_optimized_anf(state,input,side,iterations,masks);
        },expected,"serial preferred");
    };
    (void)serial_sample();
    for(int repeat=0;repeat<repeats;++repeat)
        serial_samples.push_back(serial_sample());
    const double serial_ms=median53(serial_samples);

    for(int b_block:blocks) for(int c_block:blocks) {
        if(b_block>side*2||c_block>side*2) continue;
        auto candidate=[&]() {
            return timed53([&]() {
                return run_blocked53(state,input,side,iterations,masks,b_block,c_block);
            },expected,"cache-blocked candidate");
        };
        (void)candidate();
        std::vector<double> samples;
        samples.reserve(repeats);
        for(int repeat=0;repeat<repeats;++repeat) samples.push_back(candidate());
        const double blocked_ms=median53(samples);
        std::cout<<std::fixed<<std::setprecision(6)
          <<"{\"topology\":\"heterogeneous_weighted_4d_torus\""
          <<",\"tiles_per_axis\":"<<side
          <<",\"nodes\":"<<(static_cast<uint64_t>(tile_count)*64u)
          <<",\"iterations\":"<<iterations
          <<",\"repeats\":"<<repeats
          <<",\"b_block\":"<<b_block
          <<",\"c_block\":"<<c_block
          <<",\"hardware_concurrency\":"<<std::thread::hardware_concurrency()
          <<",\"serial_ms\":"<<serial_ms
          <<",\"blocked_ms\":"<<blocked_ms
          <<",\"speedup_vs_serial\":"<<(blocked_ms>0.0?serial_ms/blocked_ms:0.0)
          <<",\"exact_match\":true"
          <<",\"coefficient_table_bytes\":"<<sizeof(COEFF_TABLE47)
          <<",\"checksum\":"<<checksum49(expected)
          <<",\"sink\":"<<sink53<<"}\n";
    }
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
        if(!run_case53(side,iterations,repeats)) {
            std::cerr<<"Pass53 configuration or exactness failure\n";
            return 3;
        }
    } catch(const std::exception& error) {
        std::cerr<<"Pass53 failure: "<<error.what()<<"\n";
        return 4;
    }
    return 0;
}
