#define MATRIXFLOW_PASS31_LIBRARY_ONLY
#include "fp4_spatial_pattern_controller_4d.cpp"
#undef MATRIXFLOW_PASS31_LIBRARY_ONLY

static AdaptiveResult30 evolve_cost33(const State23& changed_input,
        const std::vector<State23>& background,const std::vector<int>& sources,
        int side,int iterations,const std::vector<double>& dense_step_ms,
        double conversion_ms,double margin,int history_window) {
    const int n=static_cast<int>(changed_input.size());
    Sparse25 current;
    DeltaIndex27 overlay(n);
    GenerationMarks27 candidate_marks(n);
    AdaptiveResult30 result;
    std::vector<double> sparse_rate_history;
    for(int t=0;t<iterations;++t) {
        const auto sparse_start=Clock::now();
        overlay.begin();
        for(uint32_t i=0;i<current.size();++i)overlay.insert(current[i].tile,i);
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
        const double sparse_step_ms=std::chrono::duration<double,std::milli>(Clock::now()-sparse_start).count();
        result.evaluated_tile_iterations+=candidates.size();
        result.peak_deviations=std::max(result.peak_deviations,next.size());
        if(!candidates.empty()) {
            sparse_rate_history.push_back(sparse_step_ms/static_cast<double>(candidates.size()));
            if(static_cast<int>(sparse_rate_history.size())>history_window)
                sparse_rate_history.erase(sparse_rate_history.begin());
        }
        const int remaining=iterations-(t+1);
        if(remaining>0&&!candidates.empty()) {
            candidate_marks.begin();
            size_t projected=0;
            auto mark_next=[&](int tile){if(candidate_marks.mark(tile))++projected;};
            for(int tile:sources)mark_next(tile);
            for(const auto& e:next) {
                mark_next(e.tile);
                for(int dep:dependents25(e.tile,side))mark_next(dep);
            }
            projected=std::min<size_t>(n,projected);
            const double robust_rate=median25(sparse_rate_history);
            const double sparse_future=robust_rate*static_cast<double>(projected)*remaining;
            double dense_future=conversion_ms;
            for(int k=t+1;k<iterations;++k)dense_future+=dense_step_ms[k];
            result.predicted_sparse_ms=sparse_future;
            result.predicted_dense_ms=dense_future;
            if(sparse_future>dense_future*(1.0+margin)) {
                result.dense=true;
                result.switch_iteration=t+1;
                result.dense_state=materialize25(background[t+1],next);
                for(int k=t+1;k<iterations;++k)
                    result.dense_state=full_step23(result.dense_state,changed_input,side);
                return result;
            }
        }
        current.swap(next);
    }
    result.delta=std::move(current);
    return result;
}

int main(int argc,char**argv) {
    int side=8,iterations=8,changed_tiles=8,repeats=5,margin_percent=5;
    int calibration_repeats=5,history_window=3;
    std::string pattern="clustered";
    for(int i=1;i<argc;++i) {
        std::string x=argv[i];
        if(x=="--tiles"&&i+1<argc)side=std::atoi(argv[++i]);
        else if(x=="--iterations"&&i+1<argc)iterations=std::atoi(argv[++i]);
        else if(x=="--changed-tiles"&&i+1<argc)changed_tiles=std::atoi(argv[++i]);
        else if(x=="--repeats"&&i+1<argc)repeats=std::atoi(argv[++i]);
        else if(x=="--margin-percent"&&i+1<argc)margin_percent=std::atoi(argv[++i]);
        else if(x=="--pattern"&&i+1<argc)pattern=argv[++i];
        else if(x=="--calibration-repeats"&&i+1<argc)calibration_repeats=std::atoi(argv[++i]);
        else if(x=="--history-window"&&i+1<argc)history_window=std::atoi(argv[++i]);
    }
    const int n=side*side*side*side;
    if(side<2||iterations<1||repeats<1||changed_tiles<1||changed_tiles>n||
       margin_percent<0||margin_percent>100||calibration_repeats<1||
       history_window<1||history_window>16)return 2;
    dims23[0]=2*side;dims23[1]=2*side;dims23[2]=4*side;dims23[3]=4*side;init_mul();
    const auto sources=make_sources31(pattern,changed_tiles,side);
    State23 initial(n),base_input(n),changed_input(n);uint32_t seed=0x28a71ce5u;
    for(int t=0;t<n;++t)for(int k=0;k<64;++k) {
        seed=seed*1664525u+1013904223u;initial[t][k]=(seed>>24)&15;
        seed=seed*1664525u+1013904223u;base_input[t][k]=(seed>>24)&15;
    }
    changed_input=base_input;
    for(int t:sources)for(int k=0;k<64;++k)
        changed_input[t][k]^=static_cast<uint8_t>((k+t)%15+1);
    std::vector<State23> background(iterations+1);background[0]=initial;
    std::vector<double> dense_step_ms(iterations,0.0);
    for(int t=0;t<iterations;++t) {
        background[t+1]=full_step23(background[t],base_input,side);
        std::vector<double> samples;samples.reserve(calibration_repeats);
        for(int q=0;q<calibration_repeats;++q) {
            auto ds=Clock::now();
            State23 probe=full_step23(background[t],base_input,side);
            const double ms=std::chrono::duration<double,std::milli>(Clock::now()-ds).count();
            if(!equal23(probe,background[t+1]))return 5;
            samples.push_back(ms);
        }
        dense_step_ms[t]=median25(samples);
    }
    Sparse25 empty_delta;std::vector<double> conversion_samples;
    for(int q=0;q<calibration_repeats;++q) {
        auto cs=Clock::now();State23 probe=materialize25(background[0],empty_delta);
        conversion_samples.push_back(std::chrono::duration<double,std::milli>(Clock::now()-cs).count());
        if(!equal23(probe,background[0]))return 6;
    }
    const double conversion_ms=median25(conversion_samples);
    const State23 reference=full_perturbed23(initial,changed_input,side,iterations);
    const double margin=static_cast<double>(margin_percent)/100.0;
    const auto check=evolve_cost33(changed_input,background,sources,side,iterations,
                                   dense_step_ms,conversion_ms,margin,history_window);
    if(!equal23(output30(check,background.back()),reference))return 3;
    std::vector<double> sparse_ms,adaptive_ms;uint64_t checksum=0;
    int switch_iteration=-1;size_t peak=0;uint64_t work=0;bool switched=false;
    for(int r=0;r<repeats;++r) {
        auto a=Clock::now();
        auto sparse=evolve_sparse27(changed_input,background,sources,side,iterations);
        auto b=Clock::now();
        auto adaptive=evolve_cost33(changed_input,background,sources,side,iterations,
                                    dense_step_ms,conversion_ms,margin,history_window);
        auto c=Clock::now();
        State23 sparse_out=materialize25(background.back(),sparse);
        State23 adaptive_out=output30(adaptive,background.back());
        if(!equal23(sparse_out,adaptive_out)||!equal23(adaptive_out,reference))return 4;
        checksum+=hash_state27(adaptive_out);
        sparse_ms.push_back(std::chrono::duration<double,std::milli>(b-a).count());
        adaptive_ms.push_back(std::chrono::duration<double,std::milli>(c-b).count());
        switch_iteration=adaptive.switch_iteration;peak=adaptive.peak_deviations;
        work=adaptive.evaluated_tile_iterations;switched=adaptive.dense;
    }
    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"experiment\":\"pass33_robust_cost_controller\",\"pattern\":\""<<pattern
      <<"\",\"tiles_per_axis\":"<<side<<",\"tiles\":"<<n<<",\"nodes\":"<<n*64
      <<",\"iterations\":"<<iterations<<",\"changed_input_tiles\":"<<changed_tiles
      <<",\"margin_percent\":"<<margin_percent<<",\"history_window\":"<<history_window
      <<",\"calibration_repeats\":"<<calibration_repeats<<",\"repeats\":"<<repeats
      <<",\"switched_to_dense\":"<<(switched?"true":"false")
      <<",\"switch_iteration\":"<<switch_iteration<<",\"peak_deviation_tiles\":"<<peak
      <<",\"evaluated_tile_iterations\":"<<work/repeats
      <<",\"predicted_sparse_future_ms\":"<<check.predicted_sparse_ms
      <<",\"predicted_dense_future_ms\":"<<check.predicted_dense_ms
      <<",\"pass27_sparse_ms\":"<<median25(sparse_ms)
      <<",\"pass33_robust_ms\":"<<median25(adaptive_ms)
      <<",\"pass27_over_pass33\":"<<median25(sparse_ms)/median25(adaptive_ms)
      <<",\"exact_match\":true,\"background_precomputed\":true,\"checksum\":"<<checksum<<"}\n";
}
