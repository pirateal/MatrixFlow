// Pass58: sliding d-axis register window to reuse contiguous neighbour tiles.
#define PASS51_NO_MAIN
#include "fp4_weighted_4d_bounded_partition.cpp"
#undef PASS51_NO_MAIN

#include <cstddef>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

class AlignedBuffer58 {
public:
    explicit AlignedBuffer58(size_t count):ptr_(nullptr),count_(count) {
        const size_t bytes=count_*sizeof(P4);
        const size_t rounded=(bytes+63u)&~size_t(63u);
#ifdef _MSC_VER
        ptr_=static_cast<P4*>(_aligned_malloc(rounded,64));
#else
        ptr_=static_cast<P4*>(std::aligned_alloc(64,rounded));
#endif
        if(!ptr_) throw std::bad_alloc();
    }
    ~AlignedBuffer58() {
#ifdef _MSC_VER
        _aligned_free(ptr_);
#else
        std::free(ptr_);
#endif
    }
    AlignedBuffer58(const AlignedBuffer58&)=delete;
    AlignedBuffer58& operator=(const AlignedBuffer58&)=delete;
    P4* data(){return ptr_;}
    const P4* data()const{return ptr_;}
private:
    P4* ptr_;
    size_t count_;
};

static size_t mod64_58(const void* p) {
    return reinterpret_cast<uintptr_t>(p)&63u;
}

static uint64_t checksum_ptr58(const P4* values,size_t count) {
    uint64_t sum=0x9e3779b97f4a7c15ULL;
    for(size_t tile=0;tile<count;++tile)
        for(int bit=0;bit<4;++bit)
            sum^=values[tile][bit]+0x9e3779b97f4a7c15ULL+(sum<<6)+(sum>>2);
    return sum;
}

// ROLLING=false reads both d-axis neighbours by index.
// ROLLING=true walks each contiguous d row with previous/center/positive P4
// values. Every center becomes the next tile's negative-d neighbour.
template<bool ROLLING>
static P4* run_pointer58(const P4* src,const P4* input,
                         P4* buffer0,P4* buffer1,
                         int side,int iterations,const Masks& masks) {
    const int tile_count=side*side*side*side;
    std::copy(src,src+tile_count,buffer0);
    P4* current=buffer0;
    P4* next=buffer1;

    const int stride_a=side*side*side;
    const int stride_b=side*side;
    const int stride_c=side;
    const int wrap_a=(side-1)*stride_a;
    const int wrap_b=(side-1)*stride_b;
    const int wrap_c=(side-1)*stride_c;
    const int wrap_d=side-1;

    for(int step=0;step<iterations;++step) {
        for(int a=0;a<side;++a) {
            for(int b=0;b<side;++b) {
                for(int c=0;c<side;++c) {
                    const int row=((a*side+b)*side+c)*side;

                    P4 rolling_previous{};
                    P4 rolling_center{};
                    P4 rolling_first{};
                    P4 rolling_positive{};
                    if constexpr(ROLLING) {
                        rolling_previous=current[row+side-1];
                        rolling_center=current[row];
                        rolling_first=rolling_center;
                        rolling_positive=current[row+1];
                    }

                    for(int d=0;d<side;++d) {
                        const int tile=row+d;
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

                        P4 center{};
                        if constexpr(ROLLING)
                            center=rolling_center;
                        else
                            center=current[tile];
                        const P4 external_input=input[tile];
                        P4 value=pxor(center,external_input);

                        // The first six directions retain ordinary indexed reads.
                        for(int dir=0;dir<6;++dir) {
                            const int axis=dir/2;
                            const int extent=EXT[axis];
                            const int stride=STR[axis];
                            P4 term{};
                            for(int bit=0;bit<4;++bit) {
                                const U64 shifted=(dir&1)
                                    ?plus_axis(center[bit],current[neighbours[dir]][bit],
                                               masks.first[axis],stride,extent)
                                    :minus_axis(center[bit],current[neighbours[dir]][bit],
                                                masks.last[axis],stride,extent);
                                term[bit]=shifted;
                            }
                            value=pxor(value,mul_const(term,COEFF_TABLE47[residue][dir]));
                        }

                        P4 d_minus{},d_plus{};
                        for(int bit=0;bit<4;++bit) {
                            U64 negative_plane=0;
                            U64 positive_plane=0;
                            if constexpr(ROLLING) {
                                negative_plane=rolling_previous[bit];
                                positive_plane=rolling_positive[bit];
                            } else {
                                negative_plane=current[neighbours[6]][bit];
                                positive_plane=current[neighbours[7]][bit];
                            }
                            d_minus[bit]=minus_axis(center[bit],negative_plane,
                                                    masks.last[3],STR[3],EXT[3]);
                            d_plus[bit]=plus_axis(center[bit],positive_plane,
                                                  masks.first[3],STR[3],EXT[3]);
                        }
                        value=pxor(value,mul_const(d_minus,COEFF_TABLE47[residue][6]));
                        value=pxor(value,mul_const(d_plus,COEFF_TABLE47[residue][7]));
                        next[tile]=sbox_anf(value);

                        if constexpr(ROLLING) {
                            if(d+1<side) {
                                rolling_previous=rolling_center;
                                rolling_center=rolling_positive;
                                if(d+2<side)
                                    rolling_positive=current[row+d+2];
                                else
                                    rolling_positive=rolling_first;
                            }
                        }
                    }
                }
            }
        }
        std::swap(current,next);
    }
    return current;
}

static double median58(std::vector<double> values) {
    std::sort(values.begin(),values.end());
    return values[values.size()/2];
}

static uint64_t sink58=0;
template<typename Function>
static double timed58(Function&& fn,const std::vector<P4>& expected,
                      size_t count,const char* label) {
    const auto begin=Clock::now();
    const P4* result=fn();
    const auto end=Clock::now();
    if(!std::equal(result,result+count,expected.begin()))
        throw std::runtime_error(std::string("Pass58 output mismatch: ")+label);
    sink58^=checksum_ptr58(result,count);
    return std::chrono::duration<double,std::milli>(end-begin).count();
}

static bool run_case58(int side,int iterations,int repeats) {
    if(side<2||side>32||iterations<1||repeats<3||repeats>15)
        return false;
    const size_t tile_count=static_cast<size_t>(side)*side*side*side;

    std::vector<P4> state(tile_count),input(tile_count);
    uint64_t seed=0x4d463538d1b54a32ULL;
    for(size_t tile=0;tile<tile_count;++tile) for(int plane=0;plane<4;++plane) {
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
        for(size_t tile=0;tile<tile_count;++tile) {
            byte_state[tile]=dec(state[tile]);
            byte_input[tile]=dec(input[tile]);
        }
        const std::vector<Grid> scalar=run_scalar(byte_state,byte_input,side,iterations);
        for(size_t tile=0;tile<tile_count;++tile) if(dec(expected[tile])!=scalar[tile]) {
            std::cerr<<"Pass58 scalar oracle mismatch tile="<<tile<<"\n";
            return false;
        }
    }

    std::vector<P4> std_a(tile_count),std_b(tile_count);
    AlignedBuffer58 aligned_state(tile_count),aligned_input(tile_count);
    AlignedBuffer58 aligned_a(tile_count),aligned_b(tile_count);
    std::copy(state.begin(),state.end(),aligned_state.data());
    std::copy(input.begin(),input.end(),aligned_input.data());

    auto standard_direct=[&]() {
        return timed58([&]() {
            return run_pointer58<false>(state.data(),input.data(),std_a.data(),std_b.data(),
                                        side,iterations,masks);
        },expected,tile_count,"standard direct");
    };
    auto aligned_direct=[&]() {
        return timed58([&]() {
            return run_pointer58<false>(aligned_state.data(),aligned_input.data(),
                                        aligned_a.data(),aligned_b.data(),
                                        side,iterations,masks);
        },expected,tile_count,"aligned direct");
    };
    auto standard_rolling=[&]() {
        return timed58([&]() {
            return run_pointer58<true>(state.data(),input.data(),std_a.data(),std_b.data(),
                                       side,iterations,masks);
        },expected,tile_count,"standard rolling d window");
    };
    auto aligned_rolling=[&]() {
        return timed58([&]() {
            return run_pointer58<true>(aligned_state.data(),aligned_input.data(),
                                       aligned_a.data(),aligned_b.data(),
                                       side,iterations,masks);
        },expected,tile_count,"aligned rolling d window");
    };

    (void)standard_direct();
    (void)aligned_direct();
    (void)standard_rolling();
    (void)aligned_rolling();
    std::vector<double> sd,ad,sr,ar;
    sd.reserve(repeats);ad.reserve(repeats);sr.reserve(repeats);ar.reserve(repeats);
    for(int repeat=0;repeat<repeats;++repeat) {
        switch(repeat&3) {
            case 0: sd.push_back(standard_direct());ad.push_back(aligned_direct());sr.push_back(standard_rolling());ar.push_back(aligned_rolling());break;
            case 1: ad.push_back(aligned_direct());sr.push_back(standard_rolling());ar.push_back(aligned_rolling());sd.push_back(standard_direct());break;
            case 2: sr.push_back(standard_rolling());ar.push_back(aligned_rolling());sd.push_back(standard_direct());ad.push_back(aligned_direct());break;
            default: ar.push_back(aligned_rolling());sd.push_back(standard_direct());ad.push_back(aligned_direct());sr.push_back(standard_rolling());break;
        }
    }

    const double std_direct_ms=median58(sd);
    const double aligned_direct_ms=median58(ad);
    const double std_rolling_ms=median58(sr);
    const double aligned_rolling_ms=median58(ar);
    const double aligned_gain=std_direct_ms/aligned_direct_ms;
    const double rolling_gain=std_direct_ms/std_rolling_ms;
    const double combined_gain=std_direct_ms/aligned_rolling_ms;
    const double interaction=(aligned_direct_ms*std_rolling_ms)/
                             (std_direct_ms*aligned_rolling_ms);

    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"topology\":\"heterogeneous_weighted_4d_torus\""
      <<",\"tiles_per_axis\":"<<side
      <<",\"nodes\":"<<(static_cast<uint64_t>(tile_count)*64u)
      <<",\"iterations\":"<<iterations
      <<",\"repeats\":"<<repeats
      <<",\"active_four_array_bytes\":"<<(static_cast<double>(tile_count)*sizeof(P4)*4.0)
      <<",\"standard_state_mod64\":"<<mod64_58(state.data())
      <<",\"standard_input_mod64\":"<<mod64_58(input.data())
      <<",\"standard_buffer0_mod64\":"<<mod64_58(std_a.data())
      <<",\"standard_buffer1_mod64\":"<<mod64_58(std_b.data())
      <<",\"aligned_state_mod64\":"<<mod64_58(aligned_state.data())
      <<",\"aligned_input_mod64\":"<<mod64_58(aligned_input.data())
      <<",\"aligned_buffer0_mod64\":"<<mod64_58(aligned_a.data())
      <<",\"aligned_buffer1_mod64\":"<<mod64_58(aligned_b.data())
      <<",\"hardware_concurrency\":"<<std::thread::hardware_concurrency()
      <<",\"standard_direct_ms\":"<<std_direct_ms
      <<",\"aligned_direct_ms\":"<<aligned_direct_ms
      <<",\"standard_rolling_ms\":"<<std_rolling_ms
      <<",\"aligned_rolling_ms\":"<<aligned_rolling_ms
      <<",\"aligned_gain_vs_standard\":"<<aligned_gain
      <<",\"rolling_gain_vs_standard\":"<<rolling_gain
      <<",\"aligned_rolling_gain_vs_standard\":"<<combined_gain
      <<",\"alignment_rolling_interaction\":"<<interaction
      <<",\"exact_match\":true"
      <<",\"coefficient_table_bytes\":"<<sizeof(COEFF_TABLE47)
      <<",\"checksum\":"<<checksum49(expected)
      <<",\"sink\":"<<sink58<<"}\n";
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
        if(!run_case58(side,iterations,repeats)) {
            std::cerr<<"Pass58 configuration or exactness failure\n";
            return 3;
        }
    } catch(const std::exception& error) {
        std::cerr<<"Pass58 failure: "<<error.what()<<"\n";
        return 4;
    }
    return 0;
}
