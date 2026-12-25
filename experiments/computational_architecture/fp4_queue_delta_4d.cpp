// Pass 24: queue-based delta propagation for the weighted 4D FP4 lattice.
// Unlike Pass23's full-grid dirty-frontier scan, this carries only changed tiles
// forward and enqueues their local dependants.
#define MATRIXFLOW_PASS23_LIBRARY_ONLY
#include "fp4_event_driven_4d.cpp"
#undef MATRIXFLOW_PASS23_LIBRARY_ONLY

static std::vector<std::array<int,8>> build_dependents24(int side) {
    const int n=side*side*side*side;
    std::vector<std::array<int,8>> result(n);
    for(int a=0;a<side;++a)for(int b=0;b<side;++b)
    for(int c=0;c<side;++c)for(int d=0;d<side;++d) {
        const int i=tile_index(a,b,c,d,side);
        result[i] = {
            tile_index((a+side-1)%side,b,c,d,side), tile_index((a+1)%side,b,c,d,side),
            tile_index(a,(b+side-1)%side,c,d,side), tile_index(a,(b+1)%side,c,d,side),
            tile_index(a,b,(c+side-1)%side,d,side), tile_index(a,b,(c+1)%side,d,side),
            tile_index(a,b,c,(d+side-1)%side,side), tile_index(a,b,c,(d+1)%side,side)
        };
    }
    return result;
}
static State23 queue_delta24(const State23& initial,const State23& input,
    const std::vector<State23>& background,const std::vector<uint8_t>& input_changed,
    const std::vector<std::array<int,8>>& dependents,int side,int iterations,
    uint64_t* work=nullptr,uint64_t* enqueued=nullptr) {
    const int n=static_cast<int>(initial.size());
    State23 q=initial;
    // Build the fixed input-change list once; never rescan the full bitmap per step.
    std::vector<int> changed_ids;
    for(int i=0;i<n;++i) if(input_changed[i]) changed_ids.push_back(i);
    std::vector<int> dirty=changed_ids;
    // Generation stamps avoid clearing an O(n) marker array every iteration.
    std::vector<uint32_t> marked(n,0);
    uint32_t generation=1;
    for(int i:dirty) marked[i]=generation;
    uint64_t count=0,total_enqueued=dirty.size();
    for(int t=0;t<iterations;++t) {
        State23 out=background[t+1];
        for(int i:dirty) {
            const int a=i/(side*side*side), rem1=i%(side*side*side);
            const int b=rem1/(side*side), rem2=rem1%(side*side);
            const int c=rem2/side,d=rem2%side;
            out[i]=step_tile23(q,input,a,b,c,d,side);
        }
        count+=dirty.size();
        q.swap(out);
        std::vector<int> next;
        ++generation;
        if(generation==0) { std::fill(marked.begin(),marked.end(),0); generation=1; }
        auto enqueue_next=[&](int i) {
            if(marked[i]!=generation) {marked[i]=generation;next.push_back(i);}
        };
        // Inputs are the persistent event sources. Add them directly from the
        // compact list, not by scanning all tiles.
        for(int i:changed_ids) enqueue_next(i);
        // A changed result can affect itself and its eight reverse dependants.
        for(int i:dirty) if(q[i]!=background[t+1][i]) {
            enqueue_next(i);
            for(int j:dependents[i]) enqueue_next(j);
        }
        dirty.swap(next);
        total_enqueued+=dirty.size();
    }
    if(work) *work=count;
    if(enqueued) *enqueued=total_enqueued;
    return q;
}
static State23 scan_delta24(const State23& initial,const State23& input,
    const std::vector<State23>& background,const std::vector<uint8_t>& input_changed,
    int side,int iterations,uint64_t* work=nullptr) {
    return delta_perturbed23(initial,input,background,input_changed,side,iterations,work);
}
static double median24(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
#ifndef MATRIXFLOW_PASS24_LIBRARY_ONLY
int main(int argc,char**argv) {
    int side=8,iterations=8,changed_tiles=1,repeats=5;
    for(int i=1;i<argc;++i){std::string x=argv[i];
        if(x=="--tiles"&&i+1<argc)side=std::atoi(argv[++i]);
        else if(x=="--iterations"&&i+1<argc)iterations=std::atoi(argv[++i]);
        else if(x=="--changed-tiles"&&i+1<argc)changed_tiles=std::atoi(argv[++i]);
        else if(x=="--repeats"&&i+1<argc)repeats=std::atoi(argv[++i]);
    }
    if(side<2||iterations<1||repeats<1||changed_tiles<1||changed_tiles>side*side*side*side)return 2;
    dims23[0]=2*side;dims23[1]=2*side;dims23[2]=4*side;dims23[3]=4*side;
    init_mul();
    const int n=side*side*side*side;
    State23 initial(n),base_input(n),changed_input(n);
    uint32_t seed=0x24a71ce5u;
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
    std::vector<State23> background(iterations+1);
    background[0]=initial;
    for(int t=0;t<iterations;++t)background[t+1]=full_step23(background[t],base_input,side);
    const auto dependents=build_dependents24(side);
    uint64_t queue_work=0,queue_events=0,scan_work=0;
    State23 q=queue_delta24(initial,changed_input,background,input_changed,dependents,side,iterations,&queue_work,&queue_events);
    State23 s=scan_delta24(initial,changed_input,background,input_changed,side,iterations,&scan_work);
    State23 f=full_perturbed23(initial,changed_input,side,iterations);
    if(!equal23(q,s)||!equal23(q,f)){std::cerr<<"queue/scan/full mismatch\n";return 3;}
    std::vector<double> full_ms,scan_ms,queue_ms;
    uint64_t checksum=0;
    for(int r=0;r<repeats;++r) {
        auto a=Clock::now();State23 full=full_perturbed23(initial,changed_input,side,iterations);auto b=Clock::now();
        State23 scan=scan_delta24(initial,changed_input,background,input_changed,side,iterations);auto c=Clock::now();
        State23 queue=queue_delta24(initial,changed_input,background,input_changed,dependents,side,iterations);auto d=Clock::now();
        if(!equal23(full,scan)||!equal23(full,queue))return 4;
        checksum+=hash23(queue);
        full_ms.push_back(std::chrono::duration<double,std::milli>(b-a).count());
        scan_ms.push_back(std::chrono::duration<double,std::milli>(c-b).count());
        queue_ms.push_back(std::chrono::duration<double,std::milli>(d-c).count());
    }
    const double fm=median24(full_ms),sm=median24(scan_ms),qm=median24(queue_ms);
    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"experiment\":\"pass24_queue_delta_4d\",\"tiles_per_axis\":"<<side
      <<",\"tiles\":"<<n<<",\"nodes\":"<<n*64<<",\"iterations\":"<<iterations
      <<",\"changed_input_tiles\":"<<changed_tiles<<",\"repeats\":"<<repeats
      <<",\"queue_tile_iterations\":"<<queue_work<<",\"scan_tile_iterations\":"<<scan_work
      <<",\"full_tile_iterations\":"<<n*iterations<<",\"queue_events\":"<<queue_events
      <<",\"full_ms\":"<<fm<<",\"scan_delta_ms\":"<<sm<<",\"queue_delta_ms\":"<<qm
      <<",\"full_over_queue\":"<<fm/qm<<",\"scan_over_queue\":"<<sm/qm
      <<",\"exact_match\":true,\"background_precomputed\":true,\"checksum\":"<<checksum<<"}\n";
}
#endif // MATRIXFLOW_PASS24_LIBRARY_ONLY
