#define MATRIXFLOW_PASS30_LIBRARY_ONLY
#include "fp4_cost_aware_sparse_dense_4d.cpp"
#undef MATRIXFLOW_PASS30_LIBRARY_ONLY

#include <algorithm>
#include <array>
#include <random>
#include <string>

static std::array<int,4> coords31(int tile,int side) {
    const int s3=side*side*side,s2=side*side;
    return {tile/s3,(tile%s3)/s2,(tile%s2)/side,tile%side};
}

static int torus_distance31(int a,int b,int side) {
    auto x=coords31(a,side),y=coords31(b,side);
    int d=0;
    for(int k=0;k<4;++k) {
        int delta=std::abs(x[k]-y[k]);
        d+=std::min(delta,side-delta);
    }
    return d;
}

static std::vector<int> make_sources31(const std::string& pattern,int count,int side) {
    const int n=side*side*side*side;
    std::vector<int> ids(n);
    for(int i=0;i<n;++i)ids[i]=i;
    if(pattern=="clustered") {
        const int center=((side/2)*side+side/2)*side*side+
                         (side/2)*side+side/2;
        std::stable_sort(ids.begin(),ids.end(),[&](int a,int b) {
            const int da=torus_distance31(a,center,side);
            const int db=torus_distance31(b,center,side);
            return da==db?a<b:da<db;
        });
        ids.resize(count);
        return ids;
    }
    if(pattern=="random") {
        std::mt19937 rng(0x31a5c0deu+static_cast<unsigned>(side*131+count));
        std::shuffle(ids.begin(),ids.end(),rng);
        ids.resize(count);
        std::sort(ids.begin(),ids.end());
        return ids;
    }
    if(pattern=="even") {
        // Deterministic farthest-point sampling on the 4D torus. Update each
        // candidate's nearest-selected distance once per added source: O(N*K).
        std::vector<int> nearest(n,1000000);
        std::vector<uint8_t> selected(n,0);
        std::vector<int> out;out.reserve(count);
        int next=0;
        for(int k=0;k<count;++k) {
            out.push_back(next);selected[next]=1;
            for(int i=0;i<n;++i)if(!selected[i])
                nearest[i]=std::min(nearest[i],torus_distance31(i,next,side));
            int best=-1,best_distance=-1;
            for(int i=0;i<n;++i)if(!selected[i] &&
                (nearest[i]>best_distance || (nearest[i]==best_distance && (best<0||i<best)))) {
                best=i;best_distance=nearest[i];
            }
            if(k+1<count)next=best;
        }
        std::sort(out.begin(),out.end());
        return out;
    }
    throw std::invalid_argument("pattern must be clustered, even, or random");
}

#ifndef MATRIXFLOW_PASS31_LIBRARY_ONLY
int main(int argc,char**argv) {
    int side=8,iterations=8,changed_tiles=8,repeats=3,margin_percent=5;
    std::string pattern="clustered";
    for(int i=1;i<argc;++i) {
        std::string x=argv[i];
        if(x=="--tiles"&&i+1<argc)side=std::atoi(argv[++i]);
        else if(x=="--iterations"&&i+1<argc)iterations=std::atoi(argv[++i]);
        else if(x=="--changed-tiles"&&i+1<argc)changed_tiles=std::atoi(argv[++i]);
        else if(x=="--repeats"&&i+1<argc)repeats=std::atoi(argv[++i]);
        else if(x=="--margin-percent"&&i+1<argc)margin_percent=std::atoi(argv[++i]);
        else if(x=="--pattern"&&i+1<argc)pattern=argv[++i];
    }
    const int n=side*side*side*side;
    if(side<2||iterations<1||repeats<1||changed_tiles<1||changed_tiles>n||
       margin_percent<0||margin_percent>100)return 2;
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
        auto ds=Clock::now();
        background[t+1]=full_step23(background[t],base_input,side);
        dense_step_ms[t]=std::chrono::duration<double,std::milli>(Clock::now()-ds).count();
    }
    Sparse25 empty_delta;auto cs=Clock::now();
    (void)materialize25(background[0],empty_delta);
    const double conversion_ms=std::chrono::duration<double,std::milli>(Clock::now()-cs).count();
    const State23 reference=full_perturbed23(initial,changed_input,side,iterations);
    const double margin=static_cast<double>(margin_percent)/100.0;
    const auto check=evolve_cost30(changed_input,background,sources,side,iterations,dense_step_ms,conversion_ms,margin);
    if(!equal23(output30(check,background.back()),reference))return 3;
    std::vector<double> sparse_ms,adaptive_ms;uint64_t checksum=0;
    int switch_iteration=-1;size_t peak=0;uint64_t work=0;bool switched=false;
    for(int r=0;r<repeats;++r) {
        auto a=Clock::now();
        auto sparse=evolve_sparse27(changed_input,background,sources,side,iterations);
        auto b=Clock::now();
        auto adaptive=evolve_cost30(changed_input,background,sources,side,iterations,dense_step_ms,conversion_ms,margin);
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
      <<"{\"experiment\":\"pass31_spatial_pattern_controller\",\"pattern\":\""<<pattern
      <<"\",\"tiles_per_axis\":"<<side<<",\"tiles\":"<<n<<",\"nodes\":"<<n*64
      <<",\"iterations\":"<<iterations<<",\"changed_input_tiles\":"<<changed_tiles
      <<",\"margin_percent\":"<<margin_percent<<",\"repeats\":"<<repeats
      <<",\"switched_to_dense\":"<<(switched?"true":"false")
      <<",\"switch_iteration\":"<<switch_iteration<<",\"peak_deviation_tiles\":"<<peak
      <<",\"evaluated_tile_iterations\":"<<work/repeats
      <<",\"predicted_sparse_future_ms\":"<<check.predicted_sparse_ms
      <<",\"predicted_dense_future_ms\":"<<check.predicted_dense_ms
      <<",\"pass27_sparse_ms\":"<<median25(sparse_ms)
      <<",\"pass31_adaptive_ms\":"<<median25(adaptive_ms)
      <<",\"pass27_over_pass31\":"<<median25(sparse_ms)/median25(adaptive_ms)
      <<",\"exact_match\":true,\"background_precomputed\":true,\"checksum\":"<<checksum<<"}\n";
}
#endif // MATRIXFLOW_PASS31_LIBRARY_ONLY
