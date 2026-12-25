// Pass66: compare computed residues, one-byte residue cache, and eight-byte tile coefficient schedule.
#define PASS64_NO_MAIN
#include "fp4_weighted_4d_residue_modes.cpp"
#undef PASS64_NO_MAIN

static std::vector<uint8_t> build_residue_table66(int side) {
    const size_t count=static_cast<size_t>(side)*side*side*side;
    std::vector<uint8_t> table(count);
    for(int a=0;a<side;++a)
        for(int b=0;b<side;++b)
            for(int c=0;c<side;++c)
                for(int d=0;d<side;++d)
                    table[tile_index(a,b,c,d,side)]=
                        static_cast<uint8_t>((a*3+b*5+c*7+d*11)%15);
    return table;
}

static std::vector<uint8_t> build_coeff_schedule66(int side) {
    const size_t count=static_cast<size_t>(side)*side*side*side;
    std::vector<uint8_t> schedule(count*8);
    for(int a=0;a<side;++a)
        for(int b=0;b<side;++b)
            for(int c=0;c<side;++c)
                for(int d=0;d<side;++d) {
                    const size_t tile=static_cast<size_t>(tile_index(a,b,c,d,side));
                    const int residue=(a*3+b*5+c*7+d*11)%15;
                    for(int dir=0;dir<8;++dir)
                        schedule[tile*8+dir]=COEFF_TABLE47[residue][dir];
                }
    return schedule;
}

static P4* run_pointer66_coeff(const P4* src,const P4* input,
                               P4* buffer0,P4* buffer1,
                               int side,int iterations,const Masks& masks,
                               const uint8_t* coeff_schedule) {
    const int count=side*side*side*side;
    std::copy(src,src+count,buffer0);
    P4* current=buffer0;
    P4* next=buffer1;
    const int sa=side*side*side,sb=side*side,sc=side;
    const int wa=(side-1)*sa,wb=(side-1)*sb,wc=(side-1)*sc,wd=side-1;

    for(int step=0;step<iterations;++step) {
        int tile=0;
        for(int a=0;a<side;++a)
            for(int b=0;b<side;++b)
                for(int c=0;c<side;++c)
                    for(int d=0;d<side;++d,++tile) {
                        const int nb[8]={
                            tile+(a==0?wa:-sa),tile+(a+1==side?-wa:sa),
                            tile+(b==0?wb:-sb),tile+(b+1==side?-wb:sb),
                            tile+(c==0?wc:-sc),tile+(c+1==side?-wc:sc),
                            tile+(d==0?wd:-1),tile+(d+1==side?-wd:1)
                        };
                        P4 value=pxor(current[tile],input[tile]);
                        for(int dir=0;dir<8;++dir) {
                            const int axis=dir/2,stride=STR[axis],extent=EXT[axis];
                            P4 term{};
                            for(int bit=0;bit<4;++bit) {
                                const U64 shifted=(dir&1)
                                    ?plus_axis(current[tile][bit],current[nb[dir]][bit],
                                               masks.first[axis],stride,extent)
                                    :minus_axis(current[tile][bit],current[nb[dir]][bit],
                                                masks.last[axis],stride,extent);
                                term[bit]=shifted;
                            }
                            value=pxor(value,mul_const(term,coeff_schedule[
                                static_cast<size_t>(tile)*8+dir]));
                        }
                        next[tile]=sbox_anf(value);
                    }
        std::swap(current,next);
    }
    return current;
}

static double median66(std::vector<double> values) {
    std::sort(values.begin(),values.end());
    return values[values.size()/2];
}

static double build_time_residue66(int side,int repeats,uint64_t& sink) {
    std::vector<double> samples;
    samples.reserve(repeats);
    for(int r=0;r<repeats;++r) {
        const auto begin=Clock::now();
        auto table=build_residue_table66(side);
        const auto end=Clock::now();
        uint64_t hash=0;
        for(uint8_t value:table) hash=hash*131u+value;
        sink^=hash;
        samples.push_back(std::chrono::duration<double,std::milli>(end-begin).count());
    }
    return median66(samples);
}

static double build_time_coeff66(int side,int repeats,uint64_t& sink) {
    std::vector<double> samples;
    samples.reserve(repeats);
    for(int r=0;r<repeats;++r) {
        const auto begin=Clock::now();
        auto schedule=build_coeff_schedule66(side);
        const auto end=Clock::now();
        uint64_t hash=0;
        for(uint8_t value:schedule) hash=hash*131u+value;
        sink^=hash;
        samples.push_back(std::chrono::duration<double,std::milli>(end-begin).count());
    }
    return median66(samples);
}

template<typename Function>
static double time_coeff66(Function&& fn,const std::vector<P4>& expected,
                           size_t count,uint64_t& sink) {
    const auto begin=Clock::now();
    P4* result=fn();
    const auto end=Clock::now();
    if(!std::equal(result,result+count,expected.begin()))
        throw std::runtime_error("Pass66 coefficient schedule output mismatch");
    sink^=checksum64(expected);
    return std::chrono::duration<double,std::milli>(end-begin).count();
}

static bool run_case66(int side,int iterations,int repeats) {
    if(side<2||side>32||iterations<1||repeats<3||repeats>15) return false;
    const size_t count=static_cast<size_t>(side)*side*side*side;
    std::vector<P4> state(count),input(count),b0(count),b1(count);
    uint64_t seed=0x4d463636d1b54a32ULL;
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
            std::cerr<<"Pass66 scalar oracle mismatch tile "<<tile<<"\n";
            return false;
        }
    }

    uint64_t sink=0;
    const double residue_build_ms=build_time_residue66(side,repeats,sink);
    const double coeff_build_ms=build_time_coeff66(side,repeats,sink);
    const auto residue_table=build_residue_table66(side);
    const auto coeff_schedule=build_coeff_schedule66(side);

    auto computed=[&]() {
        return measure64(state.data(),input.data(),b0.data(),b1.data(),
                         side,iterations,masks,residue_table.data(),
                         false,expected,sink);
    };
    auto residue_cached=[&]() {
        return measure64(state.data(),input.data(),b0.data(),b1.data(),
                         side,iterations,masks,residue_table.data(),
                         true,expected,sink);
    };
    auto coeff_cached=[&]() {
        return time_coeff66([&]() {
            return run_pointer66_coeff(state.data(),input.data(),b0.data(),b1.data(),
                                       side,iterations,masks,coeff_schedule.data());
        },expected,count,sink);
    };

    (void)computed();(void)residue_cached();(void)coeff_cached();
    std::vector<double> computed_samples,residue_samples,coeff_samples;
    computed_samples.reserve(repeats);
    residue_samples.reserve(repeats);
    coeff_samples.reserve(repeats);
    for(int r=0;r<repeats;++r) {
        switch(r%3) {
            case 0:
                computed_samples.push_back(computed());
                residue_samples.push_back(residue_cached());
                coeff_samples.push_back(coeff_cached());
                break;
            case 1:
                residue_samples.push_back(residue_cached());
                coeff_samples.push_back(coeff_cached());
                computed_samples.push_back(computed());
                break;
            default:
                coeff_samples.push_back(coeff_cached());
                computed_samples.push_back(computed());
                residue_samples.push_back(residue_cached());
                break;
        }
    }

    const double computed_ms=median66(computed_samples);
    const double residue_kernel_ms=median66(residue_samples);
    const double coeff_kernel_ms=median66(coeff_samples);
    const double residue_total_ms=residue_build_ms+residue_kernel_ms;
    const double coeff_total_ms=coeff_build_ms+coeff_kernel_ms;

    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"topology\":\"weighted_heterogeneous_4d_torus\""
      <<",\"tiles_per_axis\":"<<side
      <<",\"nodes\":"<<(count*64)
      <<",\"iterations\":"<<iterations
      <<",\"repeats\":"<<repeats
      <<",\"residue_table_bytes\":"<<residue_table.size()
      <<",\"coefficient_schedule_bytes\":"<<coeff_schedule.size()
      <<",\"residue_build_ms\":"<<residue_build_ms
      <<",\"coefficient_schedule_build_ms\":"<<coeff_build_ms
      <<",\"computed_kernel_ms\":"<<computed_ms
      <<",\"residue_kernel_ms\":"<<residue_kernel_ms
      <<",\"coefficient_schedule_kernel_ms\":"<<coeff_kernel_ms
      <<",\"computed_total_ms\":"<<computed_ms
      <<",\"residue_total_ms\":"<<residue_total_ms
      <<",\"coefficient_schedule_total_ms\":"<<coeff_total_ms
      <<",\"residue_end_to_end_speedup\":"<<(residue_total_ms>0?computed_ms/residue_total_ms:0.0)
      <<",\"coefficient_schedule_end_to_end_speedup\":"<<(coeff_total_ms>0?computed_ms/coeff_total_ms:0.0)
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
        if(!run_case66(side,iterations,repeats)) {
            std::cerr<<"Pass66 configuration or exactness failure\n";
            return 3;
        }
    } catch(const std::exception& error) {
        std::cerr<<"Pass66 failure: "<<error.what()<<"\n";
        return 4;
    }
    return 0;
}
