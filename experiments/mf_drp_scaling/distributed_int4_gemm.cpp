// Four-host MatrixFlow INT4 GEMM scaling experiment.
// Reuses the exact packed INT4 and fused AVX2 implementation from the local
// GEMM benchmark. Each host owns a disjoint output-row interval.
#define main mf_int4_standard_bench_main
#include "../cpu_lattice_lab/int4_gemm_bench.cpp"
#undef main

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace fs=std::filesystem;
static std::uint64_t epoch_ns() {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
}
static Output scalar_rows(const Inputs& x,int first,int last) {
    Output out(std::size_t(last-first)*x.n);
    for(int i=first;i<last;++i) for(int j=0;j<x.n;++j) {
        const std::size_t ao=std::size_t(i)*x.k,bo=std::size_t(j)*x.k;
        std::int64_t sum=0;
        for(int q=0;q<x.k;++q)
            sum+=std::int32_t(get4(x.a,ao+q))*std::int32_t(get4(x.bt,bo+q));
        out[std::size_t(i-first)*x.n+j]=sum;
    }
    return out;
}
static Output packed_avx2_rows(const Inputs& x,int first,int last) {
#if defined(__AVX2__)
    if(!__builtin_cpu_supports("avx2")) throw std::runtime_error("runtime CPU lacks AVX2");
    Output out(std::size_t(last-first)*x.n);
    for(int i=first;i<last;++i) for(int j=0;j<x.n;++j) {
        const auto* a=x.a.data()+std::size_t(i)*((x.k+1)/2);
        const auto* b=x.bt.data()+std::size_t(j)*((x.k+1)/2);
        out[std::size_t(i-first)*x.n+j]=dot_packed_avx2(a,b,x.k);
    }
    return out;
#else
    (void)x;(void)first;(void)last;
    throw std::runtime_error("binary was not compiled with AVX2");
#endif
}
static int worker(int shard,int shards,int duration_ms,const char* path,double baseline_ms) {
    constexpr int DIM=512;
    if(shards<2 || shards>16 || shard<0 || shard>=shards || DIM%shards!=0 ||
       duration_ms<250 || duration_ms>30000 || !(baseline_ms>0.0)) {
        std::cerr<<"invalid shard arguments\n";return 2;
    }
    const int first=DIM*shard/shards,last=DIM*(shard+1)/shards;
    const Inputs x=make_inputs(DIM); // deterministic input prep is outside kernel timing
    Output final;
    std::uint64_t passes=0,work_hash=1469598103934665603ull,kernel_elapsed_ns=0;
    const auto wall_start=epoch_ns();
    do {
        const auto kernel_start=Clock::now();
        Output current=packed_avx2_rows(x,first,last);
        const auto kernel_finish=Clock::now();
        kernel_elapsed_ns+=static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(kernel_finish-kernel_start).count());
        final.swap(current); // prior output is released outside the timed kernel interval
        const auto h=checksum(final); // checksum / anti-elision work is outside kernel timing
        work_hash^=h+(passes*0x9e3779b97f4a7c15ull);
        work_hash*=1099511628211ull;
        g_sink^=h;
        ++passes;
    } while(kernel_elapsed_ns<static_cast<std::uint64_t>(duration_ms)*1000000ull);
    const auto wall_finish=epoch_ns();
    const auto elapsed_ns=kernel_elapsed_ns;

    const auto ref=scalar_rows(x,first,last);
    if(final!=ref) { std::cerr<<"worker scalar reference mismatch\n";return 3; }
    const auto result_hash=checksum(final);
    std::ofstream out(path);
    if(!out) { std::cerr<<"cannot create shard output\n";return 4; }
    out<<"MFDRP_GEMM_SHARD 1\n";
    out<<shard<<' '<<shards<<' '<<DIM<<' '<<DIM<<' '<<DIM<<' '
       <<first<<' '<<(last-first)<<' '<<passes<<' '<<elapsed_ns<<' '
       <<wall_start<<' '<<wall_finish<<' '<<std::setprecision(17)<<baseline_ms<<'\n';
    out<<"checksum "<<result_hash<<'\n';
    for(auto value:final) out<<value<<'\n';
    if(!out) { std::cerr<<"failed writing shard packet\n";return 5; }
    const double elapsed_ms=double(elapsed_ns)/1.0e6;
    std::cout<<"MF_DRP_INT4_SHARD shard="<<shard<<" rows="<<first<<".."<<(last-1)
             <<" passes="<<passes<<" kernel_ms="<<std::setprecision(8)<<elapsed_ms
             <<" kernel_ms_per_pass="<<(elapsed_ms/double(passes))
             <<" full_host_baseline_ms="<<baseline_ms
             <<" result_checksum="<<result_hash<<" work_checksum="<<work_hash
             <<" correctness=PASS\n";
    return 0;
}
static int verify_shards(const char* dir,int shards) {
    constexpr int DIM=512;
    if(shards<2 || shards>16 || DIM%shards!=0) return 2;
    const Inputs x=make_inputs(DIM);
    Output assembled(std::size_t(DIM)*DIM);
    std::vector<bool> covered(DIM,false);
    struct Metrics { std::uint64_t passes,elapsed,start,finish; double baseline; };
    std::vector<Metrics> metrics;
    for(int shard=0;shard<shards;++shard) {
        const fs::path path=fs::path(dir)/("worker-"+std::to_string(shard)+".txt");
        std::ifstream in(path);
        std::string magic;
        int version=0,id=-1,count=0,m=0,n=0,k=0,first=-1,rows=0;
        std::uint64_t passes=0,elapsed=0,start=0,finish=0;
        double baseline=0;
        if(!(in>>magic>>version) || magic!="MFDRP_GEMM_SHARD" || version!=1 ||
           !(in>>id>>count>>m>>n>>k>>first>>rows>>passes>>elapsed>>start>>finish>>baseline)) {
            std::cerr<<"invalid shard header id="<<shard<<'\n';return 3;
        }
        const int expected_first=DIM*shard/shards;
        const int expected_last=DIM*(shard+1)/shards;
        if(id!=shard || count!=shards || m!=DIM || n!=DIM || k!=DIM ||
           first!=expected_first || rows!=expected_last-expected_first ||
           passes==0 || elapsed==0 || finish<=start || !(baseline>0.0)) {
            std::cerr<<"shard metadata mismatch id="<<shard<<'\n';return 4;
        }
        std::string label;std::uint64_t expected_hash=0;
        if(!(in>>label>>expected_hash) || label!="checksum") return 5;
        Output part(std::size_t(rows)*DIM);
        for(auto& v:part) if(!(in>>v)) { std::cerr<<"truncated shard payload id="<<shard<<'\n';return 6; }
        std::string extra;
        if(in>>extra) { std::cerr<<"unexpected trailing shard data id="<<shard<<'\n';return 7; }
        if(checksum(part)!=expected_hash) { std::cerr<<"shard checksum mismatch id="<<shard<<'\n';return 8; }
        for(int r=0;r<rows;++r) {
            const int global=first+r;
            if(covered[global]) { std::cerr<<"duplicate row "<<global<<'\n';return 9; }
            covered[global]=true;
            std::copy_n(part.begin()+std::size_t(r)*DIM,DIM,assembled.begin()+std::size_t(global)*DIM);
        }
        metrics.push_back({passes,elapsed,start,finish,baseline});
        const double ms_per_pass=double(elapsed)/1.0e6/double(passes);
        std::cout<<"MF_DRP_SHARD_VERIFIED shard="<<shard<<" passes="<<passes
                 <<" kernel_ms_per_pass="<<std::setprecision(9)<<ms_per_pass
                 <<" single_host_baseline_ms="<<baseline<<" checksum="<<expected_hash<<"\n";
    }
    for(int r=0;r<DIM;++r) if(!covered[r]) { std::cerr<<"missing row "<<r<<'\n';return 10; }
    const Output reference=gemm_scalar_packed(x);
    if(assembled!=reference) {
        std::cerr<<"assembled result differs from full scalar reference\n";return 11;
    }
    const auto result_hash=checksum(assembled);
    std::uint64_t latest_start=0,earliest_finish=std::numeric_limits<std::uint64_t>::max();
    int slowest=0;
    std::vector<double> baselines;
    double slowest_ms=0.0;
    for(std::size_t i=0;i<metrics.size();++i) {
        latest_start=std::max(latest_start,metrics[i].start);
        earliest_finish=std::min(earliest_finish,metrics[i].finish);
        const double shard_ms=double(metrics[i].elapsed)/1.0e6/double(metrics[i].passes);
        baselines.push_back(metrics[i].baseline);
        if(shard_ms>slowest_ms) { slowest_ms=shard_ms;slowest=static_cast<int>(i); }
    }
    std::sort(baselines.begin(),baselines.end());
    const double median_baseline=(baselines.size()%2==0)
        ? (baselines[baselines.size()/2-1]+baselines[baselines.size()/2])/2.0
        : baselines[baselines.size()/2];
    const double matched_baseline=metrics[std::size_t(slowest)].baseline;
    const double speedup=matched_baseline/slowest_ms;
    std::cout<<"MF_DRP_INT4_DISTRIBUTED_REFERENCE=EXACT checksum="<<result_hash
             <<" rows="<<DIM<<" columns="<<DIM<<" K="<<DIM
             <<" total_MACs="<<(std::uint64_t(DIM)*DIM*DIM)<<"\n";
    if(earliest_finish>latest_start)
        std::cout<<"MF_DRP_INT4_COMMON_OVERLAP=PASS overlap_ns="<<(earliest_finish-latest_start)<<"\n";
    else
        std::cout<<"MF_DRP_INT4_COMMON_OVERLAP=NOT_MET\n";
    std::cout<<"MF_DRP_INT4_SCALING slowest_shard="<<slowest
             <<" slowest_shard_kernel_ms_per_pass="<<slowest_ms
             <<" matched_single_host_full_ms="<<matched_baseline
             <<" median_single_host_full_ms="<<median_baseline
             <<" compute_only_speedup_vs_matched_host="<<speedup
             <<" distributed_full_matrices_per_second="<<(1000.0/slowest_ms)<<"\n";
    std::cout<<"MF_DRP_DISTRIBUTED_INT4=PASS transport=GitHub_Actions_artifact_store_and_forward\n";
    return 0;
}
int main(int argc,char**argv) {
    try {
        if(argc==7 && std::string(argv[1])=="shard")
            return worker(std::atoi(argv[2]),std::atoi(argv[3]),std::atoi(argv[4]),argv[5],std::stod(argv[6]));
        if(argc==4 && std::string(argv[1])=="verify-shards")
            return verify_shards(argv[2],std::atoi(argv[3]));
        std::cerr<<"usage: distributed_int4_gemm shard <index> <count> <duration_ms> <output> <single_host_baseline_ms> | verify-shards <directory> <count>\n";
        return 1;
    } catch(const std::exception& e) {
        std::cerr<<"distributed INT4 error: "<<e.what()<<'\n';
        return 12;
    }
}
