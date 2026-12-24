// Pass 23: exact event-driven sparse update for changed input tiles on a 4D lattice.
#define MATRIXFLOW_PASS21_LIBRARY_ONLY
#include "fp4_compact_4d_schedule.cpp"
#undef MATRIXFLOW_PASS21_LIBRARY_ONLY

using State23 = std::vector<Grid>;
static int dims23[4];
static inline int tile_of23(int a,int b,int c,int d,int side) {
    return tile_index(a/2,b/2,c/4,d/4,side);
}
static inline uint8_t at23(const State23& q,int a,int b,int c,int d,int side) {
    a=(a+dims23[0])%dims23[0]; b=(b+dims23[1])%dims23[1];
    c=(c+dims23[2])%dims23[2]; d=(d+dims23[3])%dims23[3];
    const int tile=tile_of23(a,b,c,d,side);
    const int local=(a%2)*32+(b%2)*16+(c%4)*4+(d%4);
    return q[tile][local];
}
static Grid step_tile23(const State23& q,const State23& input,int ta,int tb,int tc,int td,int side) {
    const int tile=tile_index(ta,tb,tc,td,side);
    Grid out{};
    const auto& sbox_lut=table();
    for(int a=0;a<2;++a) for(int b=0;b<2;++b)
    for(int c=0;c<4;++c) for(int d=0;d<4;++d) {
        const int ga=ta*2+a,gb=tb*2+b,gc=tc*4+c,gd=td*4+d;
        const int local=a*32+b*16+c*4+d;
        const int co[8][4]={
            {ga-1,gb,gc,gd},{ga+1,gb,gc,gd},
            {ga,gb-1,gc,gd},{ga,gb+1,gc,gd},
            {ga,gb,gc-1,gd},{ga,gb,gc+1,gd},
            {ga,gb,gc,gd-1},{ga,gb,gc,gd+1}
        };
        uint8_t v=q[tile][local]^input[tile][local];
        for(int dir=0;dir<8;++dir) {
            const uint8_t neighbour=at23(q,co[dir][0],co[dir][1],co[dir][2],co[dir][3],side);
            v^=MUL[coefficient(ta,tb,tc,td,dir)][neighbour];
        }
        out[local]=sbox_lut[v];
    }
    return out;
}
static State23 full_step23(const State23& q,const State23& input,int side) {
    State23 out(q.size());
    for(int a=0;a<side;++a)for(int b=0;b<side;++b)
    for(int c=0;c<side;++c)for(int d=0;d<side;++d)
        out[tile_index(a,b,c,d,side)]=step_tile23(q,input,a,b,c,d,side);
    return out;
}
static State23 sparse_step23(const State23& q,const State23& input,
                             const State23& common_next,
                             const std::vector<uint8_t>& dirty,int side) {
    // Unchanged tiles still undergo the ordinary recurrence. Reuse their
    // already-computed common/background result instead of freezing old state.
    State23 out=common_next;
    for(int a=0;a<side;++a)for(int b=0;b<side;++b)
    for(int c=0;c<side;++c)for(int d=0;d<side;++d) {
        const int i=tile_index(a,b,c,d,side);
        if(dirty[i]) out[i]=step_tile23(q,input,a,b,c,d,side);
    }
    return out;
}
static std::vector<uint8_t> next_dirty23(const State23& candidate,const State23& reference,
                                         const std::vector<uint8_t>& input_changed,int side) {
    std::vector<uint8_t> dirty(candidate.size());
    for(int a=0;a<side;++a)for(int b=0;b<side;++b)
    for(int c=0;c<side;++c)for(int d=0;d<side;++d) {
        const int i=tile_index(a,b,c,d,side);
        bool changed=input_changed[i] || candidate[i]!=reference[i];
        const int nb[8]={
            tile_index((a+side-1)%side,b,c,d,side),tile_index((a+1)%side,b,c,d,side),
            tile_index(a,(b+side-1)%side,c,d,side),tile_index(a,(b+1)%side,c,d,side),
            tile_index(a,b,(c+side-1)%side,d,side),tile_index(a,b,(c+1)%side,d,side),
            tile_index(a,b,c,(d+side-1)%side,side),tile_index(a,b,c,(d+1)%side,side)
        };
        for(int k=0;k<8&&!changed;++k) changed=candidate[nb[k]]!=reference[nb[k]];
        dirty[i]=changed?1:0;
    }
    return dirty;
}
static bool equal23(const State23&a,const State23&b){return a==b;}
static State23 full_perturbed23(const State23& initial,const State23& input,int side,int iterations) {
    State23 q=initial;
    for(int t=0;t<iterations;++t) q=full_step23(q,input,side);
    return q;
}
static State23 delta_perturbed23(const State23& initial,const State23& input,
                                 const std::vector<State23>& background,
                                 const std::vector<uint8_t>& input_changed,
                                 int side,int iterations,uint64_t* work=nullptr) {
    State23 q=initial;
    std::vector<uint8_t> dirty=input_changed;
    uint64_t count=0;
    for(int t=0;t<iterations;++t) {
        q=sparse_step23(q,input,background[t+1],dirty,side);
        count+=std::count(dirty.begin(),dirty.end(),uint8_t(1));
        dirty=next_dirty23(q,background[t+1],input_changed,side);
    }
    if(work) *work=count;
    return q;
}
static double median23(std::vector<double> v) {
    std::sort(v.begin(),v.end());
    return v[v.size()/2];
}
static uint64_t hash23(const State23&q){uint64_t h=1469598103934665603ULL;for(const auto&g:q)for(uint8_t x:g)h=(h^x)*1099511628211ULL;return h;}
#ifndef MATRIXFLOW_PASS23_LIBRARY_ONLY
int main(int argc,char**argv) {
    int side=8,iterations=8,changed_tiles=1; bool smoke=false;
    for(int i=1;i<argc;++i){std::string x=argv[i];if(x=="--smoke")smoke=true;
        else if(x=="--tiles"&&i+1<argc)side=std::atoi(argv[++i]);
        else if(x=="--iterations"&&i+1<argc)iterations=std::atoi(argv[++i]);
        else if(x=="--changed-tiles"&&i+1<argc)changed_tiles=std::atoi(argv[++i]);}
    if(smoke){side=2;iterations=3;changed_tiles=1;}
    if(side<2||iterations<1||changed_tiles<1||changed_tiles>side*side*side*side)return 2;
    dims23[0]=2*side;dims23[1]=2*side;dims23[2]=4*side;dims23[3]=4*side;
    init_mul();
    const int n=side*side*side*side;
    State23 initial(n),base_input(n),changed_input(n);
    uint32_t seed=0x23a71ce5u;
    for(int t=0;t<n;++t)for(int k=0;k<64;++k){
        seed=seed*1664525u+1013904223u;initial[t][k]=(seed>>24)&15;
        seed=seed*1664525u+1013904223u;base_input[t][k]=(seed>>24)&15;
    }
    changed_input=base_input;
    std::vector<uint8_t> input_changed(n,0);
    for(int t=0;t<changed_tiles;++t){
        const int tile=(t*7919)%n;input_changed[tile]=1;
        for(int k=0;k<64;++k)changed_input[tile][k]^=static_cast<uint8_t>((k+t)%15+1);
    }
    // Build the common/background trajectory once. Delta mode reuses it.
    std::vector<State23> background(iterations+1);
    background[0]=initial;
    for(int step=0;step<iterations;++step)
        background[step+1]=full_step23(background[step],base_input,side);
    uint64_t recomputed=0;
    State23 candidate=delta_perturbed23(initial,changed_input,background,input_changed,side,iterations,&recomputed);
    State23 full_changed=full_perturbed23(initial,changed_input,side,iterations);
    if(!equal23(candidate,full_changed)) {
        std::cerr<<"event-driven result differs from full recomputation\n";
        return 3;
    }
    const int repeats=7;
    std::vector<double> full_ms,delta_ms;
    uint64_t checksum=0;
    for(int r=0;r<repeats;++r) {
        auto a=Clock::now();
        State23 f=full_perturbed23(initial,changed_input,side,iterations);
        auto b=Clock::now();
        State23 d=delta_perturbed23(initial,changed_input,background,input_changed,side,iterations);
        auto e=Clock::now();
        if(!equal23(f,d)) return 4;
        checksum^=hash23(d);
        full_ms.push_back(std::chrono::duration<double,std::milli>(b-a).count());
        delta_ms.push_back(std::chrono::duration<double,std::milli>(e-b).count());
    }
    const double full_med=median23(full_ms),delta_med=median23(delta_ms);
    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"experiment\":\"pass23_event_driven_sparse_4d_update\","
      <<"\"tiles_per_axis\":"<<side<<",\"tiles\":"<<n<<",\"nodes\":"<<n*64
      <<",\"iterations\":"<<iterations<<",\"changed_input_tiles\":"<<changed_tiles
      <<",\"recomputed_tile_iterations\":"<<recomputed
      <<",\"full_tile_iterations\":"<<n*iterations
      <<",\"additional_work_fraction\":"<<double(recomputed)/(n*iterations)
      <<",\"full_perturbed_ms\":"<<full_med<<",\"delta_perturbed_ms\":"<<delta_med
      <<",\"full_over_delta\":"<<full_med/delta_med
      <<",\"background_precomputed\":true,\"exact_match\":true,\"checksum\":"<<checksum<<"}\n";
}

#endif // MATRIXFLOW_PASS23_LIBRARY_ONLY
