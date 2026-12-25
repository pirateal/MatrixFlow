// Pass61: explicit non-aliasing contract for separate FP4 state/input/output arrays.
#define main pass60_mesh_reference_main
#include "fp4_weighted_4d_mesh.cpp"
#undef main

#include <cstddef>
#include <new>
#include <thread>
#ifdef _MSC_VER
#include <malloc.h>
#endif

#if defined(_MSC_VER)
#define MF_RESTRICT61 __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define MF_RESTRICT61 __restrict__
#else
#define MF_RESTRICT61
#endif

class AlignedBuffer54 {
public:
    explicit AlignedBuffer54(size_t count):ptr_(nullptr),count_(count) {
        const size_t bytes=count_*sizeof(P4);
        const size_t rounded=(bytes+63u)&~size_t(63u);
#ifdef _MSC_VER
        ptr_=static_cast<P4*>(_aligned_malloc(rounded,64));
#else
        ptr_=static_cast<P4*>(std::aligned_alloc(64,rounded));
#endif
        if(!ptr_) throw std::bad_alloc();
    }
    ~AlignedBuffer54() {
#ifdef _MSC_VER
        _aligned_free(ptr_);
#else
        std::free(ptr_);
#endif
    }
    AlignedBuffer54(const AlignedBuffer54&)=delete;
    AlignedBuffer54& operator=(const AlignedBuffer54&)=delete;
    P4* data(){return ptr_;}
    const P4* data()const{return ptr_;}
    size_t size()const{return count_;}
private:
    P4* ptr_;
    size_t count_;
};

static size_t mod64_54(const void* p) {
    return reinterpret_cast<uintptr_t>(p)&63u;
}

static uint64_t checksum_ptr54(const P4* values,size_t count) {
    uint64_t sum=0x9e3779b97f4a7c15ULL;
    for(size_t tile=0;tile<count;++tile)
        for(int bit=0;bit<4;++bit)
            sum^=values[tile][bit]+0x9e3779b97f4a7c15ULL+(sum<<6)+(sum>>2);
    return sum;
}

// Pointer kernel keeps the same row-major a/b/c/d traversal and exact recurrence.
// Only the storage base alignment differs between the two benchmark candidates.
static P4* run_pointer54(const P4* src,const P4* input,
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
        std::swap(current,next);
    }
    return current;
}


static P4* run_pointer61_read_restrict(const P4* MF_RESTRICT61 src,const P4* MF_RESTRICT61 input,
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
        std::swap(current,next);
    }
    return current;
}


static P4* run_pointer61_write_restrict(const P4* src,const P4* input,
                        P4* MF_RESTRICT61 buffer0,P4* MF_RESTRICT61 buffer1,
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
        std::swap(current,next);
    }
    return current;
}


static P4* run_pointer61_all(const P4* MF_RESTRICT61 src,const P4* MF_RESTRICT61 input,
                        P4* MF_RESTRICT61 buffer0,P4* MF_RESTRICT61 buffer1,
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
        std::swap(current,next);
    }
    return current;
}


#undef MF_RESTRICT61

static double median61(std::vector<double> values) {
    std::sort(values.begin(),values.end());
    return values[values.size()/2];
}

static uint64_t sink61=0;
template<typename Function>
static double timed61(Function&& fn,const std::vector<P4>& expected,
                      size_t count,const char* label) {
    const auto begin=Clock::now();
    const P4* result=fn();
    const auto end=Clock::now();
    if(!std::equal(result,result+count,expected.begin()))
        throw std::runtime_error(std::string("Pass61 output mismatch: ")+label);
    sink61^=checksum_ptr54(result,count);
    return std::chrono::duration<double,std::milli>(end-begin).count();
}

static bool run_case61(int side,int iterations,int repeats) {
    if(side<2||side>32||iterations<1||repeats<3||repeats>15)
        return false;
    const size_t tile_count=static_cast<size_t>(side)*side*side*side;
    std::vector<P4> state(tile_count),input(tile_count);
    uint64_t seed=0x4d463631d1b54a32ULL;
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
            std::cerr<<"Pass61 scalar oracle mismatch tile="<<tile<<"\n";
            return false;
        }
    }

    std::vector<P4> buffer0(tile_count),buffer1(tile_count);
    auto direct=[&]() {
        return timed61([&]() {
            return run_pointer54(state.data(),input.data(),buffer0.data(),buffer1.data(),
                                 side,iterations,masks);
        },expected,tile_count,"direct");
    };
    auto read_restrict=[&]() {
        return timed61([&]() {
            return run_pointer61_read_restrict(state.data(),input.data(),
                                               buffer0.data(),buffer1.data(),
                                               side,iterations,masks);
        },expected,tile_count,"read-side restrict");
    };
    auto write_restrict=[&]() {
        return timed61([&]() {
            return run_pointer61_write_restrict(state.data(),input.data(),
                                                buffer0.data(),buffer1.data(),
                                                side,iterations,masks);
        },expected,tile_count,"write-side restrict");
    };
    auto all_restrict=[&]() {
        return timed61([&]() {
            return run_pointer61_all(state.data(),input.data(),
                                     buffer0.data(),buffer1.data(),
                                     side,iterations,masks);
        },expected,tile_count,"all-pointer restrict");
    };

    (void)direct();(void)read_restrict();(void)write_restrict();(void)all_restrict();
    std::vector<double> d,r,w,a;
    d.reserve(repeats);r.reserve(repeats);w.reserve(repeats);a.reserve(repeats);
    for(int repeat=0;repeat<repeats;++repeat) {
        switch(repeat&3) {
            case 0: d.push_back(direct());r.push_back(read_restrict());w.push_back(write_restrict());a.push_back(all_restrict());break;
            case 1: r.push_back(read_restrict());w.push_back(write_restrict());a.push_back(all_restrict());d.push_back(direct());break;
            case 2: w.push_back(write_restrict());a.push_back(all_restrict());d.push_back(direct());r.push_back(read_restrict());break;
            default: a.push_back(all_restrict());d.push_back(direct());r.push_back(read_restrict());w.push_back(write_restrict());break;
        }
    }

    const double direct_ms=median61(d);
    const double read_ms=median61(r);
    const double write_ms=median61(w);
    const double all_ms=median61(a);
    const double read_gain=direct_ms/read_ms;
    const double write_gain=direct_ms/write_ms;
    const double all_gain=direct_ms/all_ms;

    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"topology\":\"heterogeneous_weighted_4d_torus\""
      <<",\"tiles_per_axis\":"<<side
      <<",\"nodes\":"<<(static_cast<uint64_t>(tile_count)*64u)
      <<",\"iterations\":"<<iterations
      <<",\"repeats\":"<<repeats
      <<",\"active_four_array_bytes\":"<<(static_cast<double>(tile_count)*sizeof(P4)*4.0)
      <<",\"hardware_concurrency\":"<<std::thread::hardware_concurrency()
      <<",\"direct_ms\":"<<direct_ms
      <<",\"read_restrict_ms\":"<<read_ms
      <<",\"write_restrict_ms\":"<<write_ms
      <<",\"all_restrict_ms\":"<<all_ms
      <<",\"read_restrict_gain\":"<<read_gain
      <<",\"write_restrict_gain\":"<<write_gain
      <<",\"all_restrict_gain\":"<<all_gain
      <<",\"exact_match\":true"
      <<",\"coefficient_table_bytes\":"<<sizeof(COEFF_TABLE47)
      <<",\"checksum\":"<<checksum_ptr54(expected.data(),expected.size())
      <<",\"sink\":"<<sink61<<"}\n";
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
        if(!run_case61(side,iterations,repeats)) {
            std::cerr<<"Pass61 configuration or exactness failure\n";
            return 3;
        }
    } catch(const std::exception& error) {
        std::cerr<<"Pass61 failure: "<<error.what()<<"\n";
        return 4;
    }
    return 0;
}
