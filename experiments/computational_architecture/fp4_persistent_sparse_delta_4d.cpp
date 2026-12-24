// Pass 25: persistent sparse deviations from a shared 4D FP4 background.
#define MATRIXFLOW_PASS23_LIBRARY_ONLY
#include "fp4_event_driven_4d.cpp"
#undef MATRIXFLOW_PASS23_LIBRARY_ONLY
#include <unordered_map>
#include <unordered_set>

struct Delta25 { int tile; Grid value; };
using Sparse25 = std::vector<Delta25>;
using DeltaIndex25 = std::unordered_map<int,const Grid*>;

static inline const Grid& tile_state25(const State23& background,const DeltaIndex25& index,int tile) {
    auto it=index.find(tile);
    return it==index.end()?background[tile]:*it->second;
}
static inline uint8_t read_state25(const State23& background,const DeltaIndex25& index,
                                   int a,int b,int c,int d,int side) {
    a=(a+dims23[0])%dims23[0]; b=(b+dims23[1])%dims23[1];
    c=(c+dims23[2])%dims23[2]; d=(d+dims23[3])%dims23[3];
    const int tile=tile_of23(a,b,c,d,side);
    const int local=(a%2)*32+(b%2)*16+(c%4)*4+(d%4);
    return tile_state25(background,index,tile)[local];
}
static Grid step_sparse25(const State23& background,const DeltaIndex25& index,
                          const State23& input,int ta,int tb,int tc,int td,int side) {
    const int tile=tile_index(ta,tb,tc,td,side);
    const Grid& own=tile_state25(background,index,tile);
    Grid out{};
    const auto& sbox_lut=table();
    for(int a=0;a<2;++a)for(int b=0;b<2;++b)
    for(int c=0;c<4;++c)for(int d=0;d<4;++d) {
        const int ga=ta*2+a,gb=tb*2+b,gc=tc*4+c,gd=td*4+d;
        const int local=a*32+b*16+c*4+d;
        const int co[8][4]={
            {ga-1,gb,gc,gd},{ga+1,gb,gc,gd},
            {ga,gb-1,gc,gd},{ga,gb+1,gc,gd},
            {ga,gb,gc-1,gd},{ga,gb,gc+1,gd},
            {ga,gb,gc,gd-1},{ga,gb,gc,gd+1}
        };
        uint8_t v=own[local]^input[tile][local];
        for(int dir=0;dir<8;++dir) {
            const uint8_t neighbour=read_state25(background,index,co[dir][0],co[dir][1],co[dir][2],co[dir][3],side);
            v^=MUL[coefficient(ta,tb,tc,td,dir)][neighbour];
        }
        out[local]=sbox_lut[v];
    }
    return out;
}
static std::array<int,8> dependents25(int i,int side) {
    const int a=i/(side*side*side),r1=i%(side*side*side);
    const int b=r1/(side*side),r2=r1%(side*side),c=r2/side,d=r2%side;
    return {
        tile_index((a+side-1)%side,b,c,d,side),tile_index((a+1)%side,b,c,d,side),
        tile_index(a,(b+side-1)%side,c,d,side),tile_index(a,(b+1)%side,c,d,side),
        tile_index(a,b,(c+side-1)%side,d,side),tile_index(a,b,(c+1)%side,d,side),
        tile_index(a,b,c,(d+side-1)%side,side),tile_index(a,b,c,(d+1)%side,side)
    };
}
static Sparse25 evolve_sparse25(const State23& input,const std::vector<State23>& background,
                                const std::vector<int>& sources,int side,int iterations,
                                size_t* max_delta=nullptr,uint64_t* evaluated=nullptr) {
    const int n=static_cast<int>(input.size());
    Sparse25 current;
    uint64_t work=0;
    size_t peak=0;
    for(int t=0;t<iterations;++t) {
        DeltaIndex25 index;
        index.reserve(current.size()*2+1);
        for(const auto& e:current) index.emplace(e.tile,&e.value);

        std::vector<int> candidates;
        candidates.reserve(sources.size()+current.size()*9);
        std::unordered_set<int> seen;
        seen.reserve(sources.size()+current.size()*9+1);
        auto add=[&](int tile){if(seen.insert(tile).second)candidates.push_back(tile);};
        for(int tile:sources)add(tile);
        for(const auto& e:current) {
            add(e.tile);
            for(int dep:dependents25(e.tile,side))add(dep);
        }

        Sparse25 next;
        next.reserve(candidates.size());
        for(int tile:candidates) {
            const int a=tile/(side*side*side),r1=tile%(side*side*side);
            const int b=r1/(side*side),r2=r1%(side*side),c=r2/side,d=r2%side;
            Grid value=step_sparse25(background[t],index,input,a,b,c,d,side);
            if(value!=background[t+1][tile])next.push_back({tile,std::move(value)});
        }
        work+=candidates.size();
        peak=std::max(peak,next.size());
        current.swap(next);
    }
    if(max_delta)*max_delta=peak;
    if(evaluated)*evaluated=work;
    return current;
}
static State23 materialize25(const State23& final_background,const Sparse25& delta) {
    State23 result=final_background;
    for(const auto& e:delta)result[e.tile]=e.value;
    return result;
}
static double median25(std::vector<double> v){std::sort(v.begin(),v.end());return v[v.size()/2];}
#ifndef MATRIXFLOW_PASS25_LIBRARY_ONLY
int main(int argc,char**argv) {
    int side=8,iterations=8,changed_tiles=1,repeats=5;
    for(int i=1;i<argc;++i){std::string x=argv[i];
        if(x=="--tiles"&&i+1<argc)side=std::atoi(argv[++i]);
        else if(x=="--iterations"&&i+1<argc)iterations=std::atoi(argv[++i]);
        else if(x=="--changed-tiles"&&i+1<argc)changed_tiles=std::atoi(argv[++i]);
        else if(x=="--repeats"&&i+1<argc)repeats=std::atoi(argv[++i]);
    }
    const int n=side*side*side*side;
    if(side<2||iterations<1||repeats<1||changed_tiles<1||changed_tiles>n)return 2;
    dims23[0]=2*side;dims23[1]=2*side;dims23[2]=4*side;dims23[3]=4*side;
    init_mul();
    State23 initial(n),base_input(n),changed_input(n);
    uint32_t seed=0x25a71ce5u;
    for(int t=0;t<n;++t)for(int k=0;k<64;++k){
        seed=seed*1664525u+1013904223u;initial[t][k]=(seed>>24)&15;
        seed=seed*1664525u+1013904223u;base_input[t][k]=(seed>>24)&15;
    }
    changed_input=base_input;
    std::vector<int> sources;sources.reserve(changed_tiles);
    for(int t=0;t<changed_tiles;++t){
        const int tile=(t*7919)%n;sources.push_back(tile);
        for(int k=0;k<64;++k)changed_input[tile][k]^=static_cast<uint8_t>((k+t)%15+1);
    }
    std::vector<State23> background(iterations+1);
    background[0]=initial;
    for(int t=0;t<iterations;++t)background[t+1]=full_step23(background[t],base_input,side);
    size_t peak_delta=0;uint64_t evaluated=0;
    Sparse25 sparse=evolve_sparse25(changed_input,background,sources,side,iterations,&peak_delta,&evaluated);
    State23 reconstructed=materialize25(background.back(),sparse);
    State23 full=full_perturbed23(initial,changed_input,side,iterations);
    if(!equal23(reconstructed,full)){std::cerr<<"sparse deviation reconstruction mismatch\n";return 3;}

    std::vector<double> full_ms,delta_ms,rebuild_ms;
    uint64_t checksum=0;size_t max_delta=0;uint64_t total_eval=0;
    for(int r=0;r<repeats;++r){
        auto a=Clock::now();State23 f=full_perturbed23(initial,changed_input,side,iterations);auto b=Clock::now();
        size_t p=0;uint64_t w=0;
        Sparse25 d=evolve_sparse25(changed_input,background,sources,side,iterations,&p,&w);auto c=Clock::now();
        State23 out=materialize25(background.back(),d);auto e=Clock::now();
        if(!equal23(f,out))return 4;
        checksum+=hash23(out);max_delta=std::max(max_delta,p);total_eval+=w;
        full_ms.push_back(std::chrono::duration<double,std::milli>(b-a).count());
        delta_ms.push_back(std::chrono::duration<double,std::milli>(c-b).count());
        rebuild_ms.push_back(std::chrono::duration<double,std::milli>(e-c).count());
    }
    const double fm=median25(full_ms),dm=median25(delta_ms),rm=median25(rebuild_ms);
    const size_t delta_payload=sparse.size()*sizeof(Delta25);
    const size_t background_bytes=background.size()*size_t(n)*sizeof(Grid);
    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"experiment\":\"pass25_persistent_sparse_deviation_4d\",\"tiles_per_axis\":"<<side
      <<",\"tiles\":"<<n<<",\"nodes\":"<<n*64<<",\"iterations\":"<<iterations
      <<",\"changed_input_tiles\":"<<changed_tiles<<",\"repeats\":"<<repeats
      <<",\"evaluated_tile_iterations\":"<<evaluated/repeats
      <<",\"peak_deviation_tiles\":"<<peak_delta
      <<",\"final_deviation_tiles\":"<<sparse.size()
      <<",\"delta_payload_bytes\":"<<delta_payload
      <<",\"background_trajectory_bytes\":"<<background_bytes
      <<",\"full_ms\":"<<fm<<",\"sparse_update_ms\":"<<dm
      <<",\"reconstruct_ms\":"<<rm<<",\"sparse_end_to_end_ms\":"<<dm+rm
      <<",\"full_over_sparse_e2e\":"<<fm/(dm+rm)
      <<",\"exact_match\":true,\"background_precomputed\":true,\"checksum\":"<<checksum<<"}\n";
}

#endif // MATRIXFLOW_PASS25_LIBRARY_ONLY
