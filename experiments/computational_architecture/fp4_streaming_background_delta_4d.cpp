// Pass 26: stream the common background trajectory with only two frames resident.
#define MATRIXFLOW_PASS25_LIBRARY_ONLY
#include "fp4_persistent_sparse_delta_4d.cpp"
#undef MATRIXFLOW_PASS25_LIBRARY_ONLY

static Sparse25 evolve_stream26(const State23& initial,const State23& base_input,
                                const State23& changed_input,const std::vector<int>& sources,
                                int side,int iterations,size_t* peak_delta=nullptr,
                                uint64_t* evaluated=nullptr) {
    State23 background=initial;
    Sparse25 current;
    size_t peak=0;uint64_t work=0;
    for(int t=0;t<iterations;++t) {
        // Advance the common field once, but retain only the current and next frame.
        State23 next_background=full_step23(background,base_input,side);
        DeltaIndex25 index;
        index.reserve(current.size()*2+1);
        for(const auto& e:current)index.emplace(e.tile,&e.value);

        std::vector<int> candidates;
        candidates.reserve(sources.size()+current.size()*9);
        std::unordered_set<int> seen;
        seen.reserve(sources.size()+current.size()*9+1);
        auto add=[&](int tile){if(seen.insert(tile).second)candidates.push_back(tile);};
        for(int tile:sources)add(tile);
        for(const auto& e:current){
            add(e.tile);
            for(int dep:dependents25(e.tile,side))add(dep);
        }
        Sparse25 next;
        next.reserve(candidates.size());
        for(int tile:candidates){
            const int a=tile/(side*side*side),r1=tile%(side*side*side);
            const int b=r1/(side*side),r2=r1%(side*side),c=r2/side,d=r2%side;
            Grid value=step_sparse25(background,index,changed_input,a,b,c,d,side);
            if(value!=next_background[tile])next.push_back({tile,std::move(value)});
        }
        work+=candidates.size();
        peak=std::max(peak,next.size());
        current.swap(next);
        background.swap(next_background);
    }
    if(peak_delta)*peak_delta=peak;
    if(evaluated)*evaluated=work;
    // The caller can reconstruct against the final streamed background returned separately.
    return current;
}

struct StreamResult26 { State23 background; Sparse25 deviations; };
static StreamResult26 run_stream26(const State23& initial,const State23& base_input,
                                   const State23& changed_input,const std::vector<int>& sources,
                                   int side,int iterations,size_t* peak=nullptr,uint64_t* work=nullptr) {
    State23 background=initial;
    Sparse25 current;
    size_t max_delta=0;uint64_t evaluated=0;
    for(int t=0;t<iterations;++t){
        State23 next_background=full_step23(background,base_input,side);
        DeltaIndex25 index;index.reserve(current.size()*2+1);
        for(const auto& e:current)index.emplace(e.tile,&e.value);
        std::vector<int> candidates;candidates.reserve(sources.size()+current.size()*9);
        std::unordered_set<int> seen;seen.reserve(sources.size()+current.size()*9+1);
        auto add=[&](int tile){if(seen.insert(tile).second)candidates.push_back(tile);};
        for(int tile:sources)add(tile);
        for(const auto& e:current){add(e.tile);for(int dep:dependents25(e.tile,side))add(dep);}
        Sparse25 next;next.reserve(candidates.size());
        for(int tile:candidates){
            const int a=tile/(side*side*side),r1=tile%(side*side*side);
            const int b=r1/(side*side),r2=r1%(side*side),c=r2/side,d=r2%side;
            Grid value=step_sparse25(background,index,changed_input,a,b,c,d,side);
            if(value!=next_background[tile])next.push_back({tile,std::move(value)});
        }
        evaluated+=candidates.size();max_delta=std::max(max_delta,next.size());
        current.swap(next);background.swap(next_background);
    }
    if(peak)*peak=max_delta;if(work)*work=evaluated;
    return {std::move(background),std::move(current)};
}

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
    State23 initial(n),base_input(n),changed_input(n);uint32_t seed=0x26a71ce5u;
    for(int t=0;t<n;++t)for(int k=0;k<64;++k){
        seed=seed*1664525u+1013904223u;initial[t][k]=(seed>>24)&15;
        seed=seed*1664525u+1013904223u;base_input[t][k]=(seed>>24)&15;}
    changed_input=base_input;std::vector<int> sources;sources.reserve(changed_tiles);
    for(int t=0;t<changed_tiles;++t){const int tile=(t*7919)%n;sources.push_back(tile);
        for(int k=0;k<64;++k)changed_input[tile][k]^=static_cast<uint8_t>((k+t)%15+1);}
    StreamResult26 first=run_stream26(initial,base_input,changed_input,sources,side,iterations);
    State23 reconstructed=materialize25(first.background,first.deviations);
    State23 reference=full_perturbed23(initial,changed_input,side,iterations);
    if(!equal23(reconstructed,reference)){std::cerr<<"streamed background mismatch\n";return 3;}
    std::vector<double> full_ms,stream_ms;uint64_t checksum=0;size_t peak_delta=0;uint64_t work=0;
    for(int r=0;r<repeats;++r){
        auto a=Clock::now();State23 full=full_perturbed23(initial,changed_input,side,iterations);auto b=Clock::now();
        size_t p=0;uint64_t w=0;StreamResult26 result=run_stream26(initial,base_input,changed_input,sources,side,iterations,&p,&w);auto c=Clock::now();
        State23 out=materialize25(result.background,result.deviations);
        if(!equal23(full,out))return 4;
        checksum+=hash23(out);peak_delta=std::max(peak_delta,p);work+=w;
        full_ms.push_back(std::chrono::duration<double,std::milli>(b-a).count());
        stream_ms.push_back(std::chrono::duration<double,std::milli>(c-b).count());
    }
    const double fm=median25(full_ms),sm=median25(stream_ms);
    const size_t frame_bytes=size_t(n)*sizeof(Grid),two_frame_bytes=2*frame_bytes;
    const size_t input_bytes=2*frame_bytes;
    std::cout<<std::fixed<<std::setprecision(6)
      <<"{\"experiment\":\"pass26_streaming_background_sparse_delta_4d\",\"tiles_per_axis\":"<<side
      <<",\"tiles\":"<<n<<",\"nodes\":"<<n*64<<",\"iterations\":"<<iterations
      <<",\"changed_input_tiles\":"<<changed_tiles<<",\"repeats\":"<<repeats
      <<",\"evaluated_tile_iterations\":"<<work/repeats<<",\"peak_deviation_tiles\":"<<peak_delta
      <<",\"background_frame_bytes\":"<<frame_bytes<<",\"two_frame_background_bytes\":"<<two_frame_bytes
      <<",\"stored_trajectory_frames\":2,\"avoided_full_trajectory_bytes\":"<<size_t(iterations+1)*frame_bytes
      <<",\"input_buffers_bytes\":"<<input_bytes
      <<",\"full_ms\":"<<fm<<",\"streaming_sparse_ms\":"<<sm
      <<",\"full_over_streaming\":"<<fm/sm<<",\"exact_match\":true,\"background_streamed\":true,\"checksum\":"<<checksum<<"}\n";
}
