// Pass62: compare conservative, auto-vectorised and AVX2-native code generation.
#define main pass62_mesh_reference_main
#include "fp4_weighted_4d_mesh.cpp"
#undef main

#include <thread>

static P4* run_pointer62(const P4* src,const P4* input,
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
        int tile=0;
        for(int a=0;a<side;++a) {
            for(int b=0;b<side;++b) {
                for(int c=0;c<side;++c) {
                    for(int d=0;d<side;++d,++tile) {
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

static uint64_t checksum62(const P4* values,size_t count) {
    uint64_t sum=0x9e3779b97f4a7c15ULL;
    for(size_t tile=0;tile<count;++tile)
        for(int bit=0;bit<4;++bit)
            sum^=values[tile][bit]+0x9e3779b97f4a7c15ULL+(sum<<6)+(sum>>2);
    return sum;
}

static double median62(std::vector<double> values) {
    std::sort(values.begin(),values.end());
    return values[values.size()/2];
}

template<typename Function>
static double timed62(Function&& fn,const std::vector<P4>& expected,
                      size_t count,const char* label,uint64_t& sink) {
    const auto begin=Clock::now();
    P4* result=fn();
    const auto end=Clock::now();
    if(!std::equal(result,result+count,expected.begin()))
        throw std::runtime_error(std::string("Pass62 output mismatch: ")+label);
    sink^=checksum62(result,count);
    return std::chrono::duration<double,std::milli>(end-begin).count();
}

static bool run_case62(int side,int iterations,int repeats,const std::string& variant) {
    if(side<2||side>32||iterations<1||repeats<3||repeats>15||
       variant.empty()) return false;
    const size_t tile_count=static_cast<size_t>(side)*side*side*side;

    std::vector<P4> state(tile_count),input(tile_count);
    uint64_t seed=0x4d463632d1b54a32ULL;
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
            std::cerr<<"Pass62 scalar oracle mismatch tile="<<tile<<"\n";
            return false;
        }
    }

    std::vector<P4> buffer0(tile_count),buffer1(tile_count);
    uint64_t sink=0;
    auto measure=[&]() {
        return timed62([&]() {
            return run_pointer62(state.data(),input.data(),buffer0.data(),buffer1.data(),
                                 side,iterations,masks);
        },expected,tile_count,"pointer kernel",sink);
    };
    (void)measure();
    std::vector<double> samples;
    samples.reserve(repeats);
    for(int repeat=0;repeat<repeats;++repeat)
        samples.push_back(measure());
    const double kernel_ms=median62(samples);
    const uint64_t checksum=checksum62(expected.data(),expected.size());

    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"topology\":\"heterogeneous_weighted_4d_torus\""
      <<",\"build_variant\":\""<<variant<<"\""
      <<",\"tiles_per_axis\":"<<side
      <<",\"nodes\":"<<(static_cast<uint64_t>(tile_count)*64u)
      <<",\"iterations\":"<<iterations
      <<",\"repeats\":"<<repeats
      <<",\"active_four_array_bytes\":"<<(static_cast<double>(tile_count)*sizeof(P4)*4.0)
      <<",\"hardware_concurrency\":"<<std::thread::hardware_concurrency()
      <<",\"kernel_ms\":"<<kernel_ms
      <<",\"exact_match\":true"
      <<",\"coefficient_table_bytes\":"<<sizeof(COEFF_TABLE47)
      <<",\"checksum\":"<<checksum
      <<",\"sink\":"<<sink<<"}\n";
    return true;
}

int main(int argc,char** argv) {
    int side=8,iterations=2,repeats=3;
    bool smoke=false;
    std::string variant="unspecified";
    for(int i=1;i<argc;++i) {
        const std::string arg=argv[i];
        if(arg=="--smoke") smoke=true;
        else if(arg=="--tiles"&&i+1<argc) side=std::atoi(argv[++i]);
        else if(arg=="--iterations"&&i+1<argc) iterations=std::atoi(argv[++i]);
        else if(arg=="--repeats"&&i+1<argc) repeats=std::atoi(argv[++i]);
        else if(arg=="--variant"&&i+1<argc) variant=argv[++i];
        else {std::cerr<<"Unknown or incomplete argument: "<<arg<<"\n";return 2;}
    }
    if(smoke){side=2;iterations=2;repeats=3;}
    try {
        if(!run_case62(side,iterations,repeats,variant)) {
            std::cerr<<"Pass62 configuration or exactness failure\n";
            return 3;
        }
    } catch(const std::exception& error) {
        std::cerr<<"Pass62 failure: "<<error.what()<<"\n";
        return 4;
    }
    return 0;
}
