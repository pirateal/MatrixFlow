// Pass 35: adaptive selector between exact queue-delta and scan-delta engines.
// The policy is deliberately configurable; the factory sweeps thresholds rather
// than silently promoting one threshold into the production implementation.
#define MATRIXFLOW_PASS24_LIBRARY_ONLY
#include "fp4_queue_delta_4d.cpp"
#undef MATRIXFLOW_PASS24_LIBRARY_ONLY

static double median35(std::vector<double> v) {
    std::sort(v.begin(),v.end());
    return v[v.size()/2];
}

int main(int argc,char** argv) {
    int side=12,iterations=4,changed_tiles=32,repeats=7,queue_max=64;
    for(int i=1;i<argc;++i) {
        std::string x=argv[i];
        if(x=="--tiles"&&i+1<argc) side=std::atoi(argv[++i]);
        else if(x=="--iterations"&&i+1<argc) iterations=std::atoi(argv[++i]);
        else if(x=="--changed-tiles"&&i+1<argc) changed_tiles=std::atoi(argv[++i]);
        else if(x=="--repeats"&&i+1<argc) repeats=std::atoi(argv[++i]);
        else if(x=="--queue-max"&&i+1<argc) queue_max=std::atoi(argv[++i]);
    }
    const int n=side*side*side*side;
    if(side<2||iterations<1||repeats<1||changed_tiles<1||changed_tiles>n||
       queue_max<0||queue_max>n) return 2;
    dims23[0]=2*side; dims23[1]=2*side; dims23[2]=4*side; dims23[3]=4*side;
    init_mul();

    State23 initial(n),base_input(n),changed_input(n);
    uint32_t seed=0x35a71ce5u;
    for(int t=0;t<n;++t) for(int k=0;k<64;++k) {
        seed=seed*1664525u+1013904223u; initial[t][k]=(seed>>24)&15;
        seed=seed*1664525u+1013904223u; base_input[t][k]=(seed>>24)&15;
    }
    changed_input=base_input;
    std::vector<uint8_t> input_changed(n,0);
    for(int t=0;t<changed_tiles;++t) {
        const int tile=(t*7919)%n;
        input_changed[tile]=1;
        for(int k=0;k<64;++k)
            changed_input[tile][k]^=static_cast<uint8_t>((k+t)%15+1);
    }

    std::vector<State23> background(iterations+1);
    background[0]=initial;
    for(int t=0;t<iterations;++t)
        background[t+1]=full_step23(background[t],base_input,side);

    const State23 reference=full_perturbed23(initial,changed_input,side,iterations);
    const bool choose_queue=changed_tiles<=queue_max;
    std::vector<double> scan_ms,queue_ms,adaptive_ms;
    uint64_t checksum=0;
    uint64_t queue_work=0,queue_events=0,scan_work=0;
    for(int r=0;r<repeats;++r) {
        auto a=Clock::now();
        State23 scan=scan_delta24(initial,changed_input,background,input_changed,side,iterations,&scan_work);
        auto b=Clock::now();

        auto c=Clock::now();
        const auto dependents=build_dependents24(side);
        State23 queue=queue_delta24(initial,changed_input,background,input_changed,
                                    dependents,side,iterations,&queue_work,&queue_events);
        auto d=Clock::now();

        auto e=Clock::now();
        State23 selected;
        if(choose_queue) {
            const auto adaptive_dependents=build_dependents24(side);
            selected=queue_delta24(initial,changed_input,background,input_changed,
                                   adaptive_dependents,side,iterations);
        } else {
            selected=scan_delta24(initial,changed_input,background,input_changed,side,iterations);
        }
        auto f=Clock::now();

        if(!equal23(scan,reference)||!equal23(queue,reference)||!equal23(selected,reference)) {
            std::cerr<<"adaptive queue/scan exactness mismatch\n";
            return 3;
        }
        checksum+=hash23(selected);
        scan_ms.push_back(std::chrono::duration<double,std::milli>(b-a).count());
        queue_ms.push_back(std::chrono::duration<double,std::milli>(d-c).count());
        adaptive_ms.push_back(std::chrono::duration<double,std::milli>(f-e).count());
    }
    const double sm=median35(scan_ms),qm=median35(queue_ms),am=median35(adaptive_ms);
    const double best=std::min(sm,qm);
    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"experiment\":\"pass35_queue_scan_controller\","
      <<"\"tiles_per_axis\":"<<side<<",\"tiles\":"<<n
      <<",\"iterations\":"<<iterations<<",\"changed_input_tiles\":"<<changed_tiles
      <<",\"queue_max\":"<<queue_max<<",\"selected\":\""<<(choose_queue?"queue":"scan")<<"\""
      <<",\"repeats\":"<<repeats<<",\"scan_delta_ms\":"<<sm
      <<",\"queue_delta_ms\":"<<qm<<",\"adaptive_ms\":"<<am
      <<",\"best_engine_ms\":"<<best<<",\"adaptive_regret_percent\":"<<(100.0*(am/best-1.0))
      <<",\"exact_match\":true,\"background_precomputed\":true,\"checksum\":"<<checksum<<"}\n";
}
