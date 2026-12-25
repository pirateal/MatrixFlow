// Pass39: pattern-aware queue/scan controller using a bounded first-frontier estimate.
#define MATRIXFLOW_PASS36_LIBRARY_ONLY
#include "fp4_queue_scan_spatial_4d.cpp"
#undef MATRIXFLOW_PASS36_LIBRARY_ONLY

int main(int argc,char**argv) {
    int side=12,iterations=4,changed_tiles=32,repeats=7,small_max=32;
    double frontier_ratio_max=4.5;
    std::string pattern="clustered";
    for(int i=1;i<argc;++i) {
        const std::string x=argv[i];
        if(x=="--tiles"&&i+1<argc) side=std::atoi(argv[++i]);
        else if(x=="--iterations"&&i+1<argc) iterations=std::atoi(argv[++i]);
        else if(x=="--changed-tiles"&&i+1<argc) changed_tiles=std::atoi(argv[++i]);
        else if(x=="--repeats"&&i+1<argc) repeats=std::atoi(argv[++i]);
        else if(x=="--pattern"&&i+1<argc) pattern=argv[++i];
        else if(x=="--small-max"&&i+1<argc) small_max=std::atoi(argv[++i]);
        else if(x=="--frontier-ratio-max"&&i+1<argc) frontier_ratio_max=std::atof(argv[++i]);
        else return 2;
    }
    const int n=side*side*side*side;
    if(side<2||iterations<1||repeats<1||changed_tiles<1||changed_tiles>n||
       small_max<0||frontier_ratio_max<1.0) return 2;
    dims23[0]=2*side; dims23[1]=2*side; dims23[2]=4*side; dims23[3]=4*side;
    init_mul();

    const auto sources=make_sources_spatial(pattern,changed_tiles,side);
    State23 initial(n),base_input(n),changed_input(n);
    uint32_t seed=0x39a71ce5u;
    for(int t=0;t<n;++t) for(int k=0;k<64;++k) {
        seed=seed*1664525u+1013904223u; initial[t][k]=(seed>>24)&15;
        seed=seed*1664525u+1013904223u; base_input[t][k]=(seed>>24)&15;
    }
    changed_input=base_input;
    std::vector<uint8_t> input_changed(n,0);
    for(int t=0;t<changed_tiles;++t) {
        const int tile=sources[t];
        input_changed[tile]=1;
        for(int k=0;k<64;++k)
            changed_input[tile][k]^=static_cast<uint8_t>((k+t)%15+1);
    }

    std::vector<State23> background(iterations+1);
    background[0]=initial;
    for(int t=0;t<iterations;++t)
        background[t+1]=full_step23(background[t],base_input,side);
    const State23 reference=full_perturbed23(initial,changed_input,side,iterations);

    std::vector<double> full_ms,scan_ms,queue_ms,adaptive_ms,policy_ms;
    uint64_t checksum=0;
    size_t frontier_tiles=0;
    double frontier_ratio=0.0;
    bool choose_queue=false;
    for(int r=0;r<repeats;++r) {
        auto full_start=Clock::now();
        State23 full=full_perturbed23(initial,changed_input,side,iterations);
        auto full_end=Clock::now();

        auto scan_start=Clock::now();
        State23 scan=scan_delta24(initial,changed_input,background,input_changed,side,iterations);
        auto scan_end=Clock::now();

        auto queue_start=Clock::now();
        const auto dependents=build_dependents24(side);
        State23 queue=queue_delta24(initial,changed_input,background,input_changed,
                                    dependents,side,iterations);
        auto queue_end=Clock::now();

        auto adaptive_start=Clock::now();
        auto policy_start=Clock::now();
        std::vector<int> frontier;
        frontier.reserve(sources.size()*9);
        for(int tile:sources) {
            frontier.push_back(tile);
            const auto c=coords_spatial(tile,side);
            frontier.push_back(tile_index((c[0]+side-1)%side,c[1],c[2],c[3],side));
            frontier.push_back(tile_index((c[0]+1)%side,c[1],c[2],c[3],side));
            frontier.push_back(tile_index(c[0],(c[1]+side-1)%side,c[2],c[3],side));
            frontier.push_back(tile_index(c[0],(c[1]+1)%side,c[2],c[3],side));
            frontier.push_back(tile_index(c[0],c[1],(c[2]+side-1)%side,c[3],side));
            frontier.push_back(tile_index(c[0],c[1],(c[2]+1)%side,c[3],side));
            frontier.push_back(tile_index(c[0],c[1],c[2],(c[3]+side-1)%side,side));
            frontier.push_back(tile_index(c[0],c[1],c[2],(c[3]+1)%side,side));
        }
        std::sort(frontier.begin(),frontier.end());
        frontier.erase(std::unique(frontier.begin(),frontier.end()),frontier.end());
        const size_t this_frontier=frontier.size();
        const double this_ratio=static_cast<double>(this_frontier)/changed_tiles;
        const bool this_choose_queue=changed_tiles<=small_max || this_ratio<=frontier_ratio_max;
        auto policy_end=Clock::now();

        State23 selected;
        if(this_choose_queue) {
            const auto adaptive_dependents=build_dependents24(side);
            selected=queue_delta24(initial,changed_input,background,input_changed,
                                   adaptive_dependents,side,iterations);
        } else {
            selected=scan_delta24(initial,changed_input,background,input_changed,side,iterations);
        }
        auto adaptive_end=Clock::now();

        if(!equal23(full,reference)||!equal23(scan,reference)||
           !equal23(queue,reference)||!equal23(selected,reference)) {
            std::cerr<<"frontier-aware queue/scan exactness mismatch\n";
            return 3;
        }
        checksum+=hash23(selected);
        full_ms.push_back(std::chrono::duration<double,std::milli>(full_end-full_start).count());
        scan_ms.push_back(std::chrono::duration<double,std::milli>(scan_end-scan_start).count());
        queue_ms.push_back(std::chrono::duration<double,std::milli>(queue_end-queue_start).count());
        adaptive_ms.push_back(std::chrono::duration<double,std::milli>(adaptive_end-adaptive_start).count());
        policy_ms.push_back(std::chrono::duration<double,std::milli>(policy_end-policy_start).count());
        frontier_tiles=this_frontier;
        frontier_ratio=this_ratio;
        choose_queue=this_choose_queue;
    }

    const double fm=median_spatial(full_ms),sm=median_spatial(scan_ms);
    const double qm=median_spatial(queue_ms),am=median_spatial(adaptive_ms);
    const double pm=median_spatial(policy_ms),best=std::min(sm,qm);
    const char* revision=std::getenv("GITHUB_SHA");
    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"experiment\":\"pass39_spatial_frontier_controller\",\"source_revision\":\""
      <<(revision?revision:"local")<<"\",\"compiler\":\""<<__VERSION__<<"\""
      <<",\"pattern\":\""<<pattern<<"\",\"tiles_per_axis\":"<<side
      <<",\"tiles\":"<<n<<",\"iterations\":"<<iterations
      <<",\"changed_input_tiles\":"<<changed_tiles<<",\"repeats\":"<<repeats
      <<",\"initial_frontier_tiles\":"<<frontier_tiles
      <<",\"frontier_per_source\":"<<frontier_ratio
      <<",\"small_dirty_cutoff\":"<<small_max
      <<",\"frontier_ratio_cutoff\":"<<frontier_ratio_max
      <<",\"selected\":\""<<(choose_queue?"queue":"scan")<<"\""
      <<",\"full_perturbed_ms\":"<<fm<<",\"scan_delta_ms\":"<<sm
      <<",\"queue_delta_including_index_setup_ms\":"<<qm
      <<",\"policy_decision_ms\":"<<pm<<",\"adaptive_total_ms\":"<<am
      <<",\"adaptive_regret_percent\":"<<(100.0*(am/best-1.0))
      <<",\"exact_match\":true,\"background_precomputed\":true,\"checksum\":"<<checksum<<"}\n";
}
