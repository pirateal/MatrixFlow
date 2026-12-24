// Pass 29: switch from sparse deviations to dense evolution when the frontier becomes large.
#define MATRIXFLOW_PASS27_LIBRARY_ONLY
#include "fp4_generation_stamped_sparse_4d.cpp"
#undef MATRIXFLOW_PASS27_LIBRARY_ONLY

struct AdaptiveResult29 {
    bool dense=false;
    State23 dense_state;
    Sparse25 delta;
    size_t peak_deviations=0;
    uint64_t evaluated_tile_iterations=0;
    int switch_iteration=-1;
};

static AdaptiveResult29 evolve_adaptive29(const State23& changed_input,
        const std::vector<State23>& background,const std::vector<int>& sources,
        int side,int iterations,double threshold,int min_remaining) {
    const int n=static_cast<int>(changed_input.size());
    Sparse25 current;
    DeltaIndex27 overlay(n);
    GenerationMarks27 candidate_marks(n);
    AdaptiveResult29 result;
    for(int t=0;t<iterations;++t) {
        overlay.begin();
        for(uint32_t i=0;i<current.size();++i) overlay.insert(current[i].tile,i);
        candidate_marks.begin();
        std::vector<int> candidates;
        candidates.reserve(std::min<size_t>(n,sources.size()+current.size()*9));
        auto add=[&](int tile){if(candidate_marks.mark(tile))candidates.push_back(tile);};
        for(int tile:sources)add(tile);
        for(const auto& e:current) {
            add(e.tile);
            for(int dep:dependents25(e.tile,side))add(dep);
        }
        Sparse25 next;next.reserve(candidates.size());
        for(int tile:candidates) {
            const int a=tile/(side*side*side),r1=tile%(side*side*side);
            const int b=r1/(side*side),r2=r1%(side*side),c=r2/side,d=r2%side;
            Grid value=step_sparse27(background[t],current,overlay,changed_input,a,b,c,d,side);
            if(value!=background[t+1][tile])next.push_back({tile,std::move(value)});
        }
        result.evaluated_tile_iterations+=candidates.size();
        result.peak_deviations=std::max(result.peak_deviations,next.size());
        if(static_cast<double>(next.size())>=threshold*static_cast<double>(n) && (iterations-(t+1))>=min_remaining) {
            result.dense=true;
            result.switch_iteration=t+1;
            result.dense_state=materialize25(background[t+1],next);
            for(int k=t+1;k<iterations;++k)
                result.dense_state=full_step23(result.dense_state,changed_input,side);
            return result;
        }
        current.swap(next);
    }
    result.delta=std::move(current);
    return result;
}

static State23 output29(const AdaptiveResult29& r,const State23& final_background) {
    return r.dense?r.dense_state:materialize25(final_background,r.delta);
}

int main(int argc,char**argv) {
    int side=8,iterations=8,changed_tiles=1,repeats=5,threshold_percent=50,min_remaining=2;
    for(int i=1;i<argc;++i) {
        std::string x=argv[i];
        if(x=="--tiles"&&i+1<argc)side=std::atoi(argv[++i]);
        else if(x=="--iterations"&&i+1<argc)iterations=std::atoi(argv[++i]);
        else if(x=="--changed-tiles"&&i+1<argc)changed_tiles=std::atoi(argv[++i]);
        else if(x=="--repeats"&&i+1<argc)repeats=std::atoi(argv[++i]);
        else if(x=="--threshold-percent"&&i+1<argc)threshold_percent=std::atoi(argv[++i]);
        else if(x=="--min-remaining"&&i+1<argc)min_remaining=std::atoi(argv[++i]);
    }
    const int n=side*side*side*side;
    if(side<2||iterations<1||repeats<1||changed_tiles<1||changed_tiles>n||
       threshold_percent<1||threshold_percent>100||min_remaining<0||min_remaining>=iterations)return 2;
    dims23[0]=2*side;dims23[1]=2*side;dims23[2]=4*side;dims23[3]=4*side;init_mul();
    State23 initial(n),base_input(n),changed_input(n);uint32_t seed=0x28a71ce5u;
    for(int t=0;t<n;++t)for(int k=0;k<64;++k) {
        seed=seed*1664525u+1013904223u;initial[t][k]=(seed>>24)&15;
        seed=seed*1664525u+1013904223u;base_input[t][k]=(seed>>24)&15;
    }
    changed_input=base_input;std::vector<int> sources;sources.reserve(changed_tiles);
    for(int t=0;t<changed_tiles;++t) {
        const int tile=(t*7919)%n;sources.push_back(tile);
        for(int k=0;k<64;++k)changed_input[tile][k]^=static_cast<uint8_t>((k+t)%15+1);
    }
    std::vector<State23> background(iterations+1);background[0]=initial;
    for(int t=0;t<iterations;++t)background[t+1]=full_step23(background[t],base_input,side);
    const State23 reference=full_perturbed23(initial,changed_input,side,iterations);
    const double threshold=static_cast<double>(threshold_percent)/100.0;
    const auto check=evolve_adaptive29(changed_input,background,sources,side,iterations,threshold,min_remaining);
    if(!equal23(output29(check,background.back()),reference)) {
        std::cerr<<"Adaptive output differs from full recomputation\n";return 3;
    }
    std::vector<double> sparse_ms,adaptive_ms;uint64_t checksum=0;
    int switch_iteration=-1;size_t peak=0;uint64_t work=0;bool switched=false;
    for(int r=0;r<repeats;++r) {
        auto a=Clock::now();
        auto sparse=evolve_sparse27(changed_input,background,sources,side,iterations);
        auto b=Clock::now();
        auto adaptive=evolve_adaptive29(changed_input,background,sources,side,iterations,threshold,min_remaining);
        auto c=Clock::now();
        State23 sparse_out=materialize25(background.back(),sparse);
        State23 adaptive_out=output29(adaptive,background.back());
        if(!equal23(sparse_out,adaptive_out)||!equal23(adaptive_out,reference))return 4;
        checksum+=hash_state27(adaptive_out);
        sparse_ms.push_back(std::chrono::duration<double,std::milli>(b-a).count());
        adaptive_ms.push_back(std::chrono::duration<double,std::milli>(c-b).count());
        switch_iteration=adaptive.switch_iteration;peak=adaptive.peak_deviations;
        work=adaptive.evaluated_tile_iterations;switched=adaptive.dense;
    }
    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"experiment\":\"pass29_adaptive_sparse_dense_4d\",\"tiles_per_axis\":"<<side
      <<",\"tiles\":"<<n<<",\"nodes\":"<<n*64<<",\"iterations\":"<<iterations
      <<",\"changed_input_tiles\":"<<changed_tiles<<",\"threshold_percent\":"<<threshold_percent<<",\"min_remaining\":"<<min_remaining
      <<",\"repeats\":"<<repeats<<",\"switched_to_dense\":"<<(switched?"true":"false")
      <<",\"switch_iteration\":"<<switch_iteration<<",\"peak_deviation_tiles\":"<<peak
      <<",\"evaluated_tile_iterations\":"<<work/repeats
      <<",\"pass27_sparse_ms\":"<<median25(sparse_ms)
      <<",\"pass29_adaptive_ms\":"<<median25(adaptive_ms)
      <<",\"pass27_over_pass29\":"<<median25(sparse_ms)/median25(adaptive_ms)
      <<",\"exact_match\":true,\"background_precomputed\":true,\"checksum\":"<<checksum<<"}\n";
}
