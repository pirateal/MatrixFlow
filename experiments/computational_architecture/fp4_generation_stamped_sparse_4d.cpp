// Pass 27: replace per-iteration hash containers with generation-stamped dense indices.
#define MATRIXFLOW_PASS25_LIBRARY_ONLY
#include "fp4_persistent_sparse_delta_4d.cpp"
#undef MATRIXFLOW_PASS25_LIBRARY_ONLY

#include <cstdint>

struct DeltaIndex27 {
    std::vector<uint32_t> generation;
    std::vector<uint32_t> slot;
    uint32_t current = 0;
    explicit DeltaIndex27(size_t n) : generation(n,0), slot(n,0) {}
    void begin() {
        ++current;
        if(current==0){std::fill(generation.begin(),generation.end(),0);current=1;}
    }
    void insert(int tile,uint32_t index){generation[tile]=current;slot[tile]=index;}
    int find(int tile) const {return generation[tile]==current?static_cast<int>(slot[tile]):-1;}
};

struct GenerationMarks27 {
    std::vector<uint32_t> generation;
    uint32_t current=0;
    explicit GenerationMarks27(size_t n):generation(n,0){}
    void begin(){
        ++current;
        if(current==0){std::fill(generation.begin(),generation.end(),0);current=1;}
    }
    bool mark(int tile){
        if(generation[tile]==current)return false;
        generation[tile]=current;return true;
    }
};

static inline uint8_t read_state27(const State23& background,const Sparse25& delta,
                                   const DeltaIndex27& index,int a,int b,int c,int d,int side) {
    a=(a+dims23[0])%dims23[0];b=(b+dims23[1])%dims23[1];
    c=(c+dims23[2])%dims23[2];d=(d+dims23[3])%dims23[3];
    const int tile=tile_of23(a,b,c,d,side);
    const int local=(a%2)*32+(b%2)*16+(c%4)*4+(d%4);
    const int slot=index.find(tile);
    return slot<0?background[tile][local]:delta[slot].value[local];
}

static Grid step_sparse27(const State23& background,const Sparse25& delta,
                          const DeltaIndex27& index,const State23& input,
                          int ta,int tb,int tc,int td,int side) {
    const int tile=tile_index(ta,tb,tc,td,side);
    const int own_slot=index.find(tile);
    const Grid& own=own_slot<0?background[tile]:delta[own_slot].value;
    Grid out{};
    const auto& sbox_lut=table();
    for(int a=0;a<2;++a)for(int b=0;b<2;++b)
    for(int c=0;c<4;++c)for(int d=0;d<4;++d){
        const int ga=ta*2+a,gb=tb*2+b,gc=tc*4+c,gd=td*4+d;
        const int local=a*32+b*16+c*4+d;
        const int co[8][4]={
            {ga-1,gb,gc,gd},{ga+1,gb,gc,gd},
            {ga,gb-1,gc,gd},{ga,gb+1,gc,gd},
            {ga,gb,gc-1,gd},{ga,gb,gc+1,gd},
            {ga,gb,gc,gd-1},{ga,gb,gc,gd+1}
        };
        uint8_t v=own[local]^input[tile][local];
        for(int dir=0;dir<8;++dir){
            const uint8_t neighbour=read_state27(background,delta,index,
                co[dir][0],co[dir][1],co[dir][2],co[dir][3],side);
            v^=MUL[coefficient(ta,tb,tc,td,dir)][neighbour];
        }
        out[local]=sbox_lut[v];
    }
    return out;
}

static Sparse25 evolve_sparse27(const State23& input,const std::vector<State23>& background,
                                const std::vector<int>& sources,int side,int iterations,
                                size_t* max_delta=nullptr,uint64_t* evaluated=nullptr) {
    const int n=static_cast<int>(input.size());
    Sparse25 current;
    DeltaIndex27 overlay(n);GenerationMarks27 candidate_marks(n);
    uint64_t work=0;size_t peak=0;
    for(int t=0;t<iterations;++t){
        overlay.begin();
        for(uint32_t i=0;i<current.size();++i)overlay.insert(current[i].tile,i);
        candidate_marks.begin();
        std::vector<int> candidates;
        candidates.reserve(std::min<size_t>(n,sources.size()+current.size()*9));
        auto add=[&](int tile){
            if(candidate_marks.mark(tile))candidates.push_back(tile);
        };
        for(int tile:sources)add(tile);
        for(const auto& e:current){
            add(e.tile);
            for(int dep:dependents25(e.tile,side))add(dep);
        }
        Sparse25 next;next.reserve(candidates.size());
        for(int tile:candidates){
            const int a=tile/(side*side*side),r1=tile%(side*side*side);
            const int b=r1/(side*side),r2=r1%(side*side),c=r2/side,d=r2%side;
            Grid value=step_sparse27(background[t],current,overlay,input,a,b,c,d,side);
            if(value!=background[t+1][tile])next.push_back({tile,std::move(value)});
        }
        work+=candidates.size();peak=std::max(peak,next.size());current.swap(next);
    }
    if(max_delta)*max_delta=peak;
    if(evaluated)*evaluated=work;
    return current;
}

static uint64_t hash_state27(const State23& s){return hash23(s);}
#ifndef MATRIXFLOW_PASS27_LIBRARY_ONLY
int main(int argc,char**argv){
    int side=8,iterations=8,changed_tiles=1,repeats=5;
    for(int i=1;i<argc;++i){std::string x=argv[i];
        if(x=="--tiles"&&i+1<argc)side=std::atoi(argv[++i]);
        else if(x=="--iterations"&&i+1<argc)iterations=std::atoi(argv[++i]);
        else if(x=="--changed-tiles"&&i+1<argc)changed_tiles=std::atoi(argv[++i]);
        else if(x=="--repeats"&&i+1<argc)repeats=std::atoi(argv[++i]);}
    const int n=side*side*side*side;
    if(side<2||iterations<1||repeats<1||changed_tiles<1||changed_tiles>n)return 2;
    dims23[0]=2*side;dims23[1]=2*side;dims23[2]=4*side;dims23[3]=4*side;init_mul();
    State23 initial(n),base_input(n),changed_input(n);uint32_t seed=0x27a71ce5u;
    for(int t=0;t<n;++t)for(int k=0;k<64;++k){
        seed=seed*1664525u+1013904223u;initial[t][k]=(seed>>24)&15;
        seed=seed*1664525u+1013904223u;base_input[t][k]=(seed>>24)&15;}
    changed_input=base_input;std::vector<int> sources;sources.reserve(changed_tiles);
    for(int t=0;t<changed_tiles;++t){const int tile=(t*7919)%n;sources.push_back(tile);
        for(int k=0;k<64;++k)changed_input[tile][k]^=static_cast<uint8_t>((k+t)%15+1);}
    std::vector<State23> background(iterations+1);background[0]=initial;
    for(int t=0;t<iterations;++t)background[t+1]=full_step23(background[t],base_input,side);
    const State23 reference=full_perturbed23(initial,changed_input,side,iterations);
    const auto expected=materialize25(background.back(),evolve_sparse25(changed_input,background,sources,side,iterations));
    if(!equal23(expected,reference)){std::cerr<<"Pass25 reference mismatch\n";return 3;}
    const auto optimized=materialize25(background.back(),evolve_sparse27(changed_input,background,sources,side,iterations));
    if(!equal23(optimized,reference)){std::cerr<<"Pass27 mismatch\n";return 4;}
    std::vector<double> old_ms,new_ms,full_ms;uint64_t checksum=0;size_t peak=0;uint64_t work=0;
    for(int r=0;r<repeats;++r){
        auto a=Clock::now();auto old_delta=evolve_sparse25(changed_input,background,sources,side,iterations);auto b=Clock::now();
        auto new_delta=evolve_sparse27(changed_input,background,sources,side,iterations,&peak,&work);auto c=Clock::now();
        State23 old_out=materialize25(background.back(),old_delta);
        State23 new_out=materialize25(background.back(),new_delta);
        if(!equal23(old_out,new_out)||!equal23(new_out,reference))return 5;
        checksum+=hash_state27(new_out);
        old_ms.push_back(std::chrono::duration<double,std::milli>(b-a).count());
        new_ms.push_back(std::chrono::duration<double,std::milli>(c-b).count());
    }
    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"experiment\":\"pass27_generation_stamped_sparse_index_4d\",\"tiles_per_axis\":"<<side
      <<",\"tiles\":"<<n<<",\"nodes\":"<<n*64<<",\"iterations\":"<<iterations
      <<",\"changed_input_tiles\":"<<changed_tiles<<",\"repeats\":"<<repeats
      <<",\"peak_deviation_tiles\":"<<peak<<",\"evaluated_tile_iterations\":"<<work/repeats
      <<",\"pass25_hash_containers_ms\":"<<median25(old_ms)
      <<",\"pass27_generation_stamped_ms\":"<<median25(new_ms)
      <<",\"pass25_over_pass27\":"<<median25(old_ms)/median25(new_ms)
      <<",\"exact_match\":true,\"checksum\":"<<checksum<<"}\n";
}
#endif // MATRIXFLOW_PASS27_LIBRARY_ONLY
