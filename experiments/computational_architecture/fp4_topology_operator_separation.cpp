// Pass 22: separate immutable 4D topology from mutable coefficient field.
#define MATRIXFLOW_PASS21_LIBRARY_ONLY
#include "fp4_compact_4d_schedule.cpp"
#undef MATRIXFLOW_PASS21_LIBRARY_ONLY

struct Topology22 {
    int side, n;
    std::vector<std::array<uint16_t,8>> neighbour;
    std::vector<std::array<uint8_t,8>> weight;
    explicit Topology22(int s): side(s), n(s*s*s*s), neighbour(n), weight(n) {
        if (n > 65536) throw std::runtime_error("16-bit tile index capacity exceeded");
        for (int a=0;a<s;++a) for (int b=0;b<s;++b)
        for (int c=0;c<s;++c) for (int d=0;d<s;++d) {
            const int i=tile_index(a,b,c,d,s);
            const int nb[8]={
                tile_index((a+s-1)%s,b,c,d,s), tile_index((a+1)%s,b,c,d,s),
                tile_index(a,(b+s-1)%s,c,d,s), tile_index(a,(b+1)%s,c,d,s),
                tile_index(a,b,(c+s-1)%s,d,s), tile_index(a,b,(c+1)%s,d,s),
                tile_index(a,b,c,(d+s-1)%s,s), tile_index(a,b,c,(d+1)%s,s)
            };
            for (int dir=0;dir<8;++dir) {
                neighbour[i][dir]=static_cast<uint16_t>(nb[dir]);
                weight[i][dir]=static_cast<uint8_t>(coefficient(a,b,c,d,dir));
            }
        }
    }
    size_t bytes() const { return neighbour.size()*sizeof(neighbour[0])+weight.size()*sizeof(weight[0]); }
};

static std::vector<P4> run_soa22(const std::vector<P4>& src,
                                  const std::vector<P4>& input,
                                  const Topology22& topo,
                                  const Masks& masks, int iterations) {
    std::vector<P4> current=src, next(src.size());
    for (int t=0;t<iterations;++t) {
        for (int i=0;i<topo.n;++i) {
            P4 value=pxor(current[i],input[i]);
            for (int dir=0;dir<8;++dir) {
                const int axis=dir/2, extent=EXT[axis], stride=STR[axis];
                const P4& neighbour=current[topo.neighbour[i][dir]];
                P4 term{};
                for (int bit=0;bit<4;++bit) {
                    term[bit]=(dir%2)
                        ? plus_axis(current[i][bit],neighbour[bit],masks.first[axis],stride,extent)
                        : minus_axis(current[i][bit],neighbour[bit],masks.last[axis],stride,extent);
                }
                value=pxor(value,mul_const(term,topo.weight[i][dir]));
            }
            next[i]=sbox(value);
        }
        current.swap(next);
    }
    return current;
}

static uint64_t checksum22(const std::vector<P4>& values) {
    uint64_t h=1469598103934665603ULL;
    for (const auto& p:values) for (uint64_t x:p) h=(h^x)*1099511628211ULL;
    return h;
}
static double median22(std::vector<double> v) {
    std::sort(v.begin(),v.end()); return v[v.size()/2];
}

int main(int argc,char**argv) {
    int side=12, iterations=8, repeats=9; bool smoke=false;
    for (int i=1;i<argc;++i) {
        std::string x=argv[i];
        if (x=="--smoke") smoke=true;
        else if (x=="--tiles"&&i+1<argc) side=std::atoi(argv[++i]);
        else if (x=="--iterations"&&i+1<argc) iterations=std::atoi(argv[++i]);
        else if (x=="--repeats"&&i+1<argc) repeats=std::atoi(argv[++i]);
    }
    if (smoke) { side=2; iterations=2; repeats=3; }
    if (side<2||iterations<1||repeats<3||side*side*side*side>65536) {
        std::cerr<<"invalid dimensions or 16-bit topology capacity exceeded\n"; return 2;
    }
    const int n=side*side*side*side;
    std::vector<P4> state(n),input(n);
    uint32_t seed=0x4d463432u;
    for (int i=0;i<n;++i) {
        Grid g{},x{};
        for (int k=0;k<64;++k) {
            seed=seed*1664525u+1013904223u; g[k]=(seed>>24)&15;
            seed=seed*1664525u+1013904223u; x[k]=(seed>>24)&15;
        }
        state[i]=enc(g); input[i]=enc(x);
    }
    Masks masks; init_mul();
    Schedule21 aos(side);
    const auto build0=Clock::now(); Topology22 soa(side); const auto build1=Clock::now();
    const auto expected=run_bits(state,input,side,iterations,masks);
    const auto packed=run_scheduled21(state,input,aos,masks,iterations);
    const auto separated=run_soa22(state,input,soa,masks,iterations);
    for (int i=0;i<n;++i) {
        if (dec(expected[i])!=dec(packed[i])||dec(expected[i])!=dec(separated[i])) {
            std::cerr<<"topology/operator separation mismatch at tile "<<i<<"\n"; return 3;
        }
    }
    uint64_t checksum=0;
    std::vector<double> aos_times,soa_times;
    auto sample=[&](bool separate) {
        const auto a=Clock::now();
        auto out=separate?run_soa22(state,input,soa,masks,iterations)
                         :run_scheduled21(state,input,aos,masks,iterations);
        checksum+=checksum22(out);
        const auto b=Clock::now();
        return std::chrono::duration<double,std::milli>(b-a).count();
    };
    for (int r=0;r<repeats;++r) {
        if (r%2==0) { aos_times.push_back(sample(false)); soa_times.push_back(sample(true)); }
        else { soa_times.push_back(sample(true)); aos_times.push_back(sample(false)); }
    }
    const double aos_ms=median22(aos_times), soa_ms=median22(soa_times);
    const double build_ms=std::chrono::duration<double,std::milli>(build1-build0).count();
    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"experiment\":\"pass22_topology_operator_separation\","
      <<"\"tiles_per_axis\":"<<side<<",\"tiles\":"<<n
      <<",\"nodes\":"<<n*64<<",\"iterations\":"<<iterations
      <<",\"repeats\":"<<repeats<<",\"exact_match\":true"
      <<",\"aos_interleaved_ms\":"<<aos_ms
      <<",\"soa_separated_ms\":"<<soa_ms
      <<",\"aos_over_soa\":"<<aos_ms/soa_ms
      <<",\"soa_build_ms\":"<<build_ms
      <<",\"soa_schedule_bytes\":"<<soa.bytes()
      <<",\"aos_schedule_bytes\":"<<n*sizeof(Entry21)
      <<",\"checksum\":"<<checksum<<"}\n";
}
