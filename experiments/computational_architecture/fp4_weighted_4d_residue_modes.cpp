// Pass64: measure per-tile coefficient-residue precomputation versus arithmetic.
#include <stdexcept>
#define main pass64_mesh_reference_main
#include "fp4_weighted_4d_mesh.cpp"
#undef main

static P4* run_pointer64(const P4* src,const P4* input,P4* buffer0,P4* buffer1,
                         int side,int iterations,const Masks& masks,
                         const uint8_t* residue_table,bool precomputed) {
    const int count=side*side*side*side;
    std::copy(src,src+count,buffer0);
    P4* current=buffer0; P4* next=buffer1;
    const int sa=side*side*side,sb=side*side,sc=side;
    const int wa=(side-1)*sa,wb=(side-1)*sb,wc=(side-1)*sc,wd=side-1;
    for(int step=0;step<iterations;++step) {
        int tile=0;
        for(int a=0;a<side;++a) for(int b=0;b<side;++b)
        for(int c=0;c<side;++c) for(int d=0;d<side;++d,++tile) {
            const int residue=precomputed ? residue_table[tile] : (a*3+b*5+c*7+d*11)%15;
            const int nb[8]={tile+(a==0?wa:-sa),tile+(a+1==side?-wa:sa),
                tile+(b==0?wb:-sb),tile+(b+1==side?-wb:sb),
                tile+(c==0?wc:-sc),tile+(c+1==side?-wc:sc),
                tile+(d==0?wd:-1),tile+(d+1==side?-wd:1)};
            P4 value=pxor(current[tile],input[tile]);
            for(int dir=0;dir<8;++dir) {
                const int axis=dir/2,stride=STR[axis],extent=EXT[axis];
                P4 term{};
                for(int bit=0;bit<4;++bit) {
                    term[bit]=(dir&1)
                      ?plus_axis(current[tile][bit],current[nb[dir]][bit],masks.first[axis],stride,extent)
                      :minus_axis(current[tile][bit],current[nb[dir]][bit],masks.last[axis],stride,extent);
                }
                value=pxor(value,mul_const(term,COEFF_TABLE47[residue][dir]));
            }
            next[tile]=sbox_anf(value);
        }
        std::swap(current,next);
    }
    return current;
}
static uint64_t checksum64(const std::vector<P4>& values) {
    uint64_t h=0x9e3779b97f4a7c15ULL;
    for(const auto& p:values) for(uint64_t x:p) h^=x+0x9e3779b97f4a7c15ULL+(h<<6)+(h>>2);
    return h;
}
static double median64(std::vector<double> v) {
    std::sort(v.begin(),v.end()); return v[v.size()/2];
}
static double measure64(const P4* src,const P4* input,P4* b0,P4* b1,
                        int side,int it,const Masks& masks,const uint8_t* residues,
                        bool precomputed,const std::vector<P4>& expected,uint64_t& sink) {
    auto t0=Clock::now();
    P4* out=run_pointer64(src,input,b0,b1,side,it,masks,residues,precomputed);
    auto t1=Clock::now();
    if(!std::equal(out,out+expected.size(),expected.begin()))
        throw std::runtime_error("Pass64 exactness mismatch");
    sink^=out[0][0]+out[expected.size()-1][3];
    return std::chrono::duration<double,std::milli>(t1-t0).count();
}
#ifndef PASS64_NO_MAIN
int main(int argc,char** argv) {
    int side=12,it=4,reps=7; bool smoke=false;
    for(int i=1;i<argc;++i) {
        std::string x=argv[i];
        if(x=="--smoke") smoke=true;
        else if(x=="--tiles"&&i+1<argc) side=std::atoi(argv[++i]);
        else if(x=="--iterations"&&i+1<argc) it=std::atoi(argv[++i]);
        else if(x=="--repeats"&&i+1<argc) reps=std::atoi(argv[++i]);
        else return 2;
    }
    if(smoke){side=2;it=2;reps=3;}
    if(side<2||side>32||it<1||reps<3||reps>15)return 2;
    const size_t count=static_cast<size_t>(side)*side*side*side;
    std::vector<P4> state(count),input(count),b0(count),b1(count);
    uint64_t seed=0x4d463634d1b54a32ULL;
    for(size_t i=0;i<count;++i) for(int p=0;p<4;++p) {
        seed^=seed>>12;seed^=seed<<25;seed^=seed>>27;state[i][p]=seed*0x2545F4914F6CDD1DULL;
        seed^=seed>>12;seed^=seed<<25;seed^=seed>>27;input[i][p]=seed*0x2545F4914F6CDD1DULL;
    }
    std::vector<uint8_t> residues(count);
    for(int a=0;a<side;++a)for(int b=0;b<side;++b)for(int c=0;c<side;++c)for(int d=0;d<side;++d)
        residues[tile_index(a,b,c,d,side)]=static_cast<uint8_t>((a*3+b*5+c*7+d*11)%15);
    init_mul(); Masks masks;
    const auto expected=run_bits_optimized_anf(state,input,side,it,masks);
    if(side==2) {
        std::vector<Grid> byte_state(count),byte_input(count);
        for(size_t i=0;i<count;++i) {
            byte_state[i]=dec(state[i]);
            byte_input[i]=dec(input[i]);
        }
        const auto scalar=run_scalar(byte_state,byte_input,side,it);
        for(size_t i=0;i<count;++i) if(dec(expected[i])!=scalar[i]) {
            std::cerr<<"Pass64 scalar oracle mismatch tile "<<i<<"\n";
            return 4;
        }
    }

    uint64_t sink=0;
    auto computed=[&]() {
        return measure64(state.data(),input.data(),b0.data(),b1.data(),side,it,masks,
                         residues.data(),false,expected,sink);
    };
    auto precomputed=[&]() {
        return measure64(state.data(),input.data(),b0.data(),b1.data(),side,it,masks,
                         residues.data(),true,expected,sink);
    };

    // Warm both paths, then rotate timing order to reduce frequency/thermal bias.
    (void)computed();
    (void)precomputed();
    std::vector<double> computed_samples,precomputed_samples;
    computed_samples.reserve(reps);
    precomputed_samples.reserve(reps);
    for(int r=0;r<reps;++r) {
        if((r&1)==0) {
            computed_samples.push_back(computed());
            precomputed_samples.push_back(precomputed());
        } else {
            precomputed_samples.push_back(precomputed());
            computed_samples.push_back(computed());
        }
    }
    const double computed_ms=median64(computed_samples);
    const double precomputed_ms=median64(precomputed_samples);
    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"topology\":\"weighted_heterogeneous_4d_torus\""
      <<",\"tiles_per_axis\":"<<side
      <<",\"nodes\":"<<(count*64)
      <<",\"iterations\":"<<it
      <<",\"repeats\":"<<reps
      <<",\"residue_table_bytes\":"<<count
      <<",\"computed_kernel_ms\":"<<computed_ms
      <<",\"precomputed_kernel_ms\":"<<precomputed_ms
      <<",\"precomputed_speedup\":"<<(precomputed_ms>0?computed_ms/precomputed_ms:0.0)
      <<",\"exact_match\":true"
      <<",\"checksum\":"<<checksum64(expected)
      <<",\"sink\":"<<sink<<"}\n";
    return 0;
}
#endif // PASS64_NO_MAIN
