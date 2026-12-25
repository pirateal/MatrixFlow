// Research Factory: compare queue and scan delta engines under matched 4D spatial patterns.
// The queue timing includes construction of its dependent-index table; shared background
// construction is reported separately so end-to-end totals can be reconstructed.
#define MATRIXFLOW_PASS24_LIBRARY_ONLY
#include "fp4_queue_delta_4d.cpp"
#undef MATRIXFLOW_PASS24_LIBRARY_ONLY

#include <random>
#include <stdexcept>

static std::array<int,4> coords_spatial(int tile,int side) {
    const int s3=side*side*side,s2=side*side;
    return {tile/s3,(tile%s3)/s2,(tile%s2)/side,tile%side};
}
static int torus_distance_spatial(int a,int b,int side) {
    const auto x=coords_spatial(a,side),y=coords_spatial(b,side);
    int d=0;
    for(int k=0;k<4;++k) {
        const int delta=std::abs(x[k]-y[k]);
        d+=std::min(delta,side-delta);
    }
    return d;
}
static std::vector<int> make_sources_spatial(const std::string& pattern,int count,int side) {
    const int n=side*side*side*side;
    std::vector<int> ids(n);
    for(int i=0;i<n;++i) ids[i]=i;
    if(pattern=="clustered") {
        const int center=((side/2)*side+side/2)*side*side+(side/2)*side+side/2;
        std::stable_sort(ids.begin(),ids.end(),[&](int a,int b) {
            const int da=torus_distance_spatial(a,center,side);
            const int db=torus_distance_spatial(b,center,side);
            return da==db?a<b:da<db;
        });
        ids.resize(count);
        return ids;
    }
    if(pattern=="random") {
        std::mt19937 rng(0x35a71ce5u+static_cast<unsigned>(side*131+count));
        std::shuffle(ids.begin(),ids.end(),rng);
        ids.resize(count);
        std::sort(ids.begin(),ids.end());
        return ids;
    }
    if(pattern=="even") {
        std::vector<int> nearest(n,1000000);
        std::vector<uint8_t> selected(n,0);
        std::vector<int> out;
        out.reserve(count);
        int next=0;
        for(int k=0;k<count;++k) {
            out.push_back(next);
            selected[next]=1;
            for(int i=0;i<n;++i) if(!selected[i])
                nearest[i]=std::min(nearest[i],torus_distance_spatial(i,next,side));
            int best=-1,best_distance=-1;
            for(int i=0;i<n;++i) if(!selected[i] &&
                (nearest[i]>best_distance || (nearest[i]==best_distance && (best<0||i<best)))) {
                best=i;
                best_distance=nearest[i];
            }
            if(k+1<count) next=best;
        }
        std::sort(out.begin(),out.end());
        return out;
    }
    throw std::invalid_argument("pattern must be clustered, even, or random");
}
static double median_spatial(std::vector<double> v) {
    std::sort(v.begin(),v.end());
    return v[v.size()/2];
}

#ifndef MATRIXFLOW_PASS36_LIBRARY_ONLY
int main(int argc,char**argv) {
    int side=12,iterations=4,changed_tiles=32,repeats=7;
    std::string pattern="clustered";
    for(int i=1;i<argc;++i) {
        const std::string x=argv[i];
        if(x=="--tiles"&&i+1<argc) side=std::atoi(argv[++i]);
        else if(x=="--iterations"&&i+1<argc) iterations=std::atoi(argv[++i]);
        else if(x=="--changed-tiles"&&i+1<argc) changed_tiles=std::atoi(argv[++i]);
        else if(x=="--repeats"&&i+1<argc) repeats=std::atoi(argv[++i]);
        else if(x=="--pattern"&&i+1<argc) pattern=argv[++i];
        else return 2;
    }
    const int n=side*side*side*side;
    if(side<2||iterations<1||repeats<1||changed_tiles<1||changed_tiles>n) return 2;
    dims23[0]=2*side; dims23[1]=2*side; dims23[2]=4*side; dims23[3]=4*side;
    init_mul();

    const auto sources=make_sources_spatial(pattern,changed_tiles,side);
    State23 initial(n),base_input(n),changed_input(n);
    uint32_t seed=0x35a71ce5u;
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

    const auto bg_start=Clock::now();
    std::vector<State23> background(iterations+1);
    background[0]=initial;
    for(int t=0;t<iterations;++t)
        background[t+1]=full_step23(background[t],base_input,side);
    const double background_ms=std::chrono::duration<double,std::milli>(Clock::now()-bg_start).count();

    const State23 reference=full_perturbed23(initial,changed_input,side,iterations);
    // Estimate first dependency frontier for a future locality-aware selector.
    // Keep the measurement separate; this is not yet a production policy.
    const auto frontier_start=Clock::now();
    const auto frontier_dependents=build_dependents24(side);
    std::vector<uint8_t> frontier_mark(n,0);
    size_t initial_frontier_tiles=0;
    auto mark_frontier=[&](int tile) { if(!frontier_mark[tile]) { frontier_mark[tile]=1; ++initial_frontier_tiles; } };
    for(int tile:sources) { mark_frontier(tile); for(int dep:frontier_dependents[tile]) mark_frontier(dep); }
    const double frontier_measure_ms=std::chrono::duration<double,std::milli>(Clock::now()-frontier_start).count();
    std::vector<double> full_ms,scan_ms,queue_ms,queue_setup_ms;
    uint64_t checksum=0,last_queue_work=0,last_queue_events=0,last_scan_work=0;
    for(int r=0;r<repeats;++r) {
        auto a=Clock::now();
        State23 full=full_perturbed23(initial,changed_input,side,iterations);
        auto b=Clock::now();

        auto c=Clock::now();
        State23 scan=scan_delta24(initial,changed_input,background,input_changed,side,iterations,&last_scan_work);
        auto d=Clock::now();

        auto e=Clock::now();
        const auto dep_start=Clock::now();
        const auto dependents=build_dependents24(side);
        const auto dep_end=Clock::now();
        State23 queue=queue_delta24(initial,changed_input,background,input_changed,
                                    dependents,side,iterations,&last_queue_work,&last_queue_events);
        auto f=Clock::now();

        if(!equal23(full,reference)||!equal23(scan,reference)||!equal23(queue,reference)) {
            std::cerr<<"spatial queue/scan/full exactness mismatch\n";
            return 3;
        }
        checksum+=hash23(queue);
        full_ms.push_back(std::chrono::duration<double,std::milli>(b-a).count());
        scan_ms.push_back(std::chrono::duration<double,std::milli>(d-c).count());
        queue_ms.push_back(std::chrono::duration<double,std::milli>(f-e).count());
        queue_setup_ms.push_back(std::chrono::duration<double,std::milli>(dep_end-dep_start).count());
    }
    const double fm=median_spatial(full_ms),sm=median_spatial(scan_ms);
    const double qm=median_spatial(queue_ms),qsetup=median_spatial(queue_setup_ms);
    const char* revision=std::getenv("GITHUB_SHA");
    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"experiment\":\"pass36_queue_scan_spatial_pattern\",\"source_revision\":\""
      <<(revision?revision:"local")<<"\",\"compiler\":\""<<__VERSION__<<"\""
      <<",\"pattern\":\""<<pattern<<"\",\"tiles_per_axis\":"<<side
      <<",\"tiles\":"<<n<<",\"nodes\":"<<n*64<<",\"iterations\":"<<iterations
      <<",\"changed_input_tiles\":"<<changed_tiles<<",\"repeats\":"<<repeats
      <<",\"initial_frontier_tiles\":"<<initial_frontier_tiles
      <<",\"initial_frontier_fraction\":"<<(static_cast<double>(initial_frontier_tiles)/n)
      <<",\"frontier_measure_ms\":"<<frontier_measure_ms
      <<",\"background_build_ms\":"<<background_ms
      <<",\"full_perturbed_ms\":"<<fm<<",\"scan_delta_ms\":"<<sm
      <<",\"queue_delta_including_index_setup_ms\":"<<qm
      <<",\"queue_index_setup_ms\":"<<qsetup
      <<",\"scan_end_to_end_estimate_ms\":"<<(background_ms+sm)
      <<",\"queue_end_to_end_estimate_ms\":"<<(background_ms+qm)
      <<",\"scan_over_queue\":"<<(sm/qm)
      <<",\"queue_tile_iterations\":"<<last_queue_work
      <<",\"scan_tile_iterations\":"<<last_scan_work
      <<",\"queue_events\":"<<last_queue_events
      <<",\"background_precomputed_for_incremental_timing\":true"
      <<",\"exact_match\":true,\"checksum\":"<<checksum<<"}\n";
}

#endif // MATRIXFLOW_PASS36_LIBRARY_ONLY
