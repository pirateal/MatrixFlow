// Pass55: compile-time unrolling of the contiguous innermost d axis.
#define PASS51_NO_MAIN
#include "fp4_weighted_4d_bounded_partition.cpp"
#undef PASS51_NO_MAIN

#if defined(_MSC_VER)
#define MF_PASS55_FORCEINLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define MF_PASS55_FORCEINLINE inline __attribute__((always_inline))
#else
#define MF_PASS55_FORCEINLINE inline
#endif

static MF_PASS55_FORCEINLINE P4 compute_tile55(const P4* current,const P4* input,
                                int side,int a,int b,int c,int d,
                                const Masks& masks) {
    const int stride_a=side*side*side;
    const int stride_b=side*side;
    const int stride_c=side;
    const int wrap_a=(side-1)*stride_a;
    const int wrap_b=(side-1)*stride_b;
    const int wrap_c=(side-1)*stride_c;
    const int wrap_d=side-1;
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
    return sbox_anf(value);
}

template<int UNROLL>
static void update_unrolled55(const std::vector<P4>& current,
                              const std::vector<P4>& input,
                              std::vector<P4>& next,
                              int side,const Masks& masks) {
    static_assert(UNROLL==1||UNROLL==2||UNROLL==4||UNROLL==8,
                  "Unsupported Pass55 unroll factor");
    const P4* cur=current.data();
    const P4* in=input.data();
    P4* out=next.data();

    for(int a=0;a<side;++a) {
        for(int b=0;b<side;++b) {
            for(int c=0;c<side;++c) {
                int d=0;
                // Full unrolled groups have no per-lane bounds branch.
                for(;d+UNROLL<=side;d+=UNROLL) {
                    for(int lane=0;lane<UNROLL;++lane) {
                        const int current_d=d+lane;
                        const int tile=((a*side+b)*side+c)*side+current_d;
                        out[tile]=compute_tile55(cur,in,side,a,b,c,current_d,masks);
                    }
                }
                // The scalar tail covers side lengths not divisible by UNROLL.
                for(;d<side;++d) {
                    const int tile=((a*side+b)*side+c)*side+d;
                    out[tile]=compute_tile55(cur,in,side,a,b,c,d,masks);
                }
            }
        }
    }
}

template<int UNROLL>
static std::vector<P4> run_unrolled55(const std::vector<P4>& src,
                                      const std::vector<P4>& input,
                                      int side,int iterations,
                                      const Masks& masks) {
    if(src.size()!=input.size())
        throw std::runtime_error("Pass55 state/input size mismatch");
    std::vector<P4> current=src;
    std::vector<P4> next(src.size());
    for(int step=0;step<iterations;++step) {
        update_unrolled55<UNROLL>(current,input,next,side,masks);
        current.swap(next);
    }
    return current;
}

static double median55(std::vector<double> values) {
    std::sort(values.begin(),values.end());
    return values[values.size()/2];
}

static uint64_t sink55=0;
template<typename Function>
static double timed55(Function&& fn,const std::vector<P4>& expected,
                      const char* label) {
    const auto begin=Clock::now();
    const std::vector<P4> output=fn();
    const auto end=Clock::now();
    if(output!=expected)
        throw std::runtime_error(std::string("Pass55 output mismatch: ")+label);
    sink55^=checksum49(output);
    return std::chrono::duration<double,std::milli>(end-begin).count();
}

static bool run_case55(int side,int iterations,int repeats) {
    if(side<2||side>32||iterations<1||repeats<3||repeats>15)
        return false;
    const int tile_count=side*side*side*side;
    std::vector<P4> state(tile_count),input(tile_count);
    uint64_t seed=0x4d463535d1b54a32ULL;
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
            std::cerr<<"Pass55 scalar oracle mismatch tile="<<tile<<"\n";
            return false;
        }
    }

    auto serial=[&]() {
        return timed55([&]() {
            return run_bits_optimized_anf(state,input,side,iterations,masks);
        },expected,"preferred serial");
    };
    auto measure1=[&]() {
        return timed55([&]() {
            return run_unrolled55<1>(state,input,side,iterations,masks);
        },expected,"d unroll 1");
    };
    auto measure2=[&]() {
        return timed55([&]() {
            return run_unrolled55<2>(state,input,side,iterations,masks);
        },expected,"d unroll 2");
    };
    auto measure4=[&]() {
        return timed55([&]() {
            return run_unrolled55<4>(state,input,side,iterations,masks);
        },expected,"d unroll 4");
    };
    auto measure8=[&]() {
        return timed55([&]() {
            return run_unrolled55<8>(state,input,side,iterations,masks);
        },expected,"d unroll 8");
    };

    (void)serial();(void)measure1();(void)measure2();(void)measure4();(void)measure8();
    std::vector<double> base_samples,u1,u2,u4,u8;
    for(int repeat=0;repeat<repeats;++repeat) {
        switch(repeat%5) {
            case 0: base_samples.push_back(serial());u1.push_back(measure1());u2.push_back(measure2());u4.push_back(measure4());u8.push_back(measure8());break;
            case 1: u1.push_back(measure1());u2.push_back(measure2());u4.push_back(measure4());u8.push_back(measure8());base_samples.push_back(serial());break;
            case 2: u2.push_back(measure2());u4.push_back(measure4());u8.push_back(measure8());base_samples.push_back(serial());u1.push_back(measure1());break;
            case 3: u4.push_back(measure4());u8.push_back(measure8());base_samples.push_back(serial());u1.push_back(measure1());u2.push_back(measure2());break;
            default: u8.push_back(measure8());base_samples.push_back(serial());u1.push_back(measure1());u2.push_back(measure2());u4.push_back(measure4());break;
        }
    }

    const double base=median55(base_samples);
    const double times[]={median55(u1),median55(u2),median55(u4),median55(u8)};
    const int factors[]={1,2,4,8};
    for(int i=0;i<4;++i) {
        std::cout<<std::fixed<<std::setprecision(6)
          <<"{\"topology\":\"heterogeneous_weighted_4d_torus\""
          <<",\"tiles_per_axis\":"<<side
          <<",\"nodes\":"<<(static_cast<uint64_t>(tile_count)*64u)
          <<",\"iterations\":"<<iterations
          <<",\"repeats\":"<<repeats
          <<",\"d_unroll_factor\":"<<factors[i]
          <<",\"hardware_concurrency\":"<<std::thread::hardware_concurrency()
          <<",\"serial_ms\":"<<base
          <<",\"unrolled_ms\":"<<times[i]
          <<",\"speedup_vs_serial\":"<<(times[i]>0.0?base/times[i]:0.0)
          <<",\"exact_match\":true"
          <<",\"coefficient_table_bytes\":"<<sizeof(COEFF_TABLE47)
          <<",\"checksum\":"<<checksum49(expected)
          <<",\"sink\":"<<sink55<<"}\n";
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
        if(!run_case55(side,iterations,repeats)) {
            std::cerr<<"Pass55 configuration or exactness failure\n";
            return 3;
        }
    } catch(const std::exception& error) {
        std::cerr<<"Pass55 failure: "<<error.what()<<"\n";
        return 4;
    }
    return 0;
}
#undef MF_PASS55_FORCEINLINE
