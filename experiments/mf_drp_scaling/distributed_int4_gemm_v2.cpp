// MatrixFlow distributed packed-INT4 GEMM v2.
// Dimension-generic worker with compact binary shard packets for cache-scaling tests.
#define main mf_int4_standard_bench_main
#include "../cpu_lattice_lab/int4_gemm_bench.cpp"
#undef main

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <cstring>

namespace fs = std::filesystem;

static std::uint64_t epoch_ns_v2() {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
}

static Output scalar_rows_v2(const Inputs& x, int first, int last) {
    Output out(std::size_t(last-first) * std::size_t(x.n));
    for (int i=first; i<last; ++i) for (int j=0; j<x.n; ++j) {
        const std::size_t ao=std::size_t(i)*std::size_t(x.k);
        const std::size_t bo=std::size_t(j)*std::size_t(x.k);
        std::int64_t sum=0;
        for (int q=0; q<x.k; ++q)
            sum += std::int32_t(get4(x.a,ao+std::size_t(q))) *
                   std::int32_t(get4(x.bt,bo+std::size_t(q)));
        out[std::size_t(i-first)*std::size_t(x.n)+std::size_t(j)] = sum;
    }
    return out;
}

static Output packed_avx2_rows_v2(const Inputs& x, int first, int last) {
#if defined(__AVX2__)
    if (!__builtin_cpu_supports("avx2")) throw std::runtime_error("runtime CPU lacks AVX2");
    Output out(std::size_t(last-first) * std::size_t(x.n));
    for (int i=first; i<last; ++i) for (int j=0; j<x.n; ++j) {
        const auto* a=x.a.data()+std::size_t(i)*std::size_t((x.k+1)/2);
        const auto* b=x.bt.data()+std::size_t(j)*std::size_t((x.k+1)/2);
        out[std::size_t(i-first)*std::size_t(x.n)+std::size_t(j)] =
            dot_packed_avx2(a,b,x.k);
    }
    return out;
#else
    (void)x;(void)first;(void)last;
    throw std::runtime_error("binary was not compiled with AVX2");
#endif
}

static double full_baseline_ms_v2(const Inputs& x) {
#if defined(__AVX2__)
    if (!__builtin_cpu_supports("avx2")) throw std::runtime_error("runtime CPU lacks AVX2");
#else
    throw std::runtime_error("binary was not compiled with AVX2");
#endif
    std::vector<double> samples;
    samples.reserve(3);
    {
        auto warm=gemm_fused_avx2(x);
        g_sink ^= checksum(warm);
    }
    for (int rep=0; rep<3; ++rep) {
        const auto start=Clock::now();
        auto value=gemm_fused_avx2(x);
        const auto finish=Clock::now();
        g_sink ^= checksum(value);
        samples.push_back(std::chrono::duration<double,std::milli>(finish-start).count());
    }
    std::sort(samples.begin(),samples.end());
    return samples[1];
}

template<class T>
static void write_binary_value(std::ofstream& out, const T& v) {
    out.write(reinterpret_cast<const char*>(&v), static_cast<std::streamsize>(sizeof(T)));
    if (!out) throw std::runtime_error("failed writing binary shard packet");
}
template<class T>
static void read_binary_value(std::ifstream& in, T& v) {
    in.read(reinterpret_cast<char*>(&v), static_cast<std::streamsize>(sizeof(T)));
    if (!in) throw std::runtime_error("truncated binary shard header or payload");
}

static void write_shard_packet_v2(const char* path, int dim, int shard, int shards,
                                  int first, int rows, std::uint64_t passes,
                                  std::uint64_t elapsed_ns, std::uint64_t start_ns,
                                  std::uint64_t finish_ns, double baseline_ms,
                                  const Output& values) {
    const std::uint64_t expected=std::uint64_t(rows)*std::uint64_t(dim);
    if (values.size()!=expected) throw std::runtime_error("binary payload shape mismatch");
    const std::int64_t bound=std::int64_t(dim)*64;
    std::ofstream out(path,std::ios::binary);
    if (!out) throw std::runtime_error("cannot create binary shard packet");
    const char magic[8]={'M','F','D','R','P','I','4','2'};
    out.write(magic,sizeof(magic));
    const std::uint32_t version=2, d=static_cast<std::uint32_t>(dim);
    const std::uint32_t s=static_cast<std::uint32_t>(shard);
    const std::uint32_t count=static_cast<std::uint32_t>(shards);
    const std::uint32_t f=static_cast<std::uint32_t>(first);
    const std::uint32_t r=static_cast<std::uint32_t>(rows);
    write_binary_value(out,version); write_binary_value(out,d);
    write_binary_value(out,s); write_binary_value(out,count);
    write_binary_value(out,f); write_binary_value(out,r);
    write_binary_value(out,passes); write_binary_value(out,elapsed_ns);
    write_binary_value(out,start_ns); write_binary_value(out,finish_ns);
    write_binary_value(out,baseline_ms);
    const std::uint64_t result_hash=checksum(values);
    write_binary_value(out,result_hash);
    for (const auto v:values) {
        if (v < -bound || v > bound || v < std::numeric_limits<std::int32_t>::min() ||
            v > std::numeric_limits<std::int32_t>::max())
            throw std::runtime_error("INT32 packet storage bound exceeded");
        const auto compact=static_cast<std::int32_t>(v);
        write_binary_value(out,compact);
    }
    out.close();
    if (!out) throw std::runtime_error("failed closing binary shard packet");
}

static int worker_v2(int dim, int shard, int shards, int duration_ms, const char* path) {
    if (dim<64 || dim>8192 || (dim & (dim-1))!=0 ||
        shards<2 || shards>16 || shard<0 || shard>=shards || dim%shards!=0 ||
        duration_ms<500 || duration_ms>60000) {
        std::cerr<<"invalid worker arguments\n"; return 2;
    }
    const Inputs x=make_inputs(dim);
    const double baseline_ms=full_baseline_ms_v2(x);
    const int first=dim*shard/shards, last=dim*(shard+1)/shards;
    Output final;
    std::uint64_t passes=0, work_hash=1469598103934665603ull, elapsed_ns=0;
    const auto wall_start=epoch_ns_v2();
    do {
        const auto start=Clock::now();
        Output current=packed_avx2_rows_v2(x,first,last);
        const auto finish=Clock::now();
        elapsed_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(finish-start).count());
        final.swap(current);
        const auto h=checksum(final);
        work_hash ^= h + (passes*0x9e3779b97f4a7c15ull);
        work_hash *= 1099511628211ull;
        g_sink ^= h;
        ++passes;
    } while (elapsed_ns < std::uint64_t(duration_ms)*1000000ull);
    const auto wall_finish=epoch_ns_v2();

    const auto reference=scalar_rows_v2(x,first,last);
    if (final!=reference) {
        std::cerr<<"worker scalar reference mismatch\n"; return 3;
    }
    write_shard_packet_v2(path,dim,shard,shards,first,last-first,passes,
                          elapsed_ns,wall_start,wall_finish,baseline_ms,final);
    const double kernel_ms=double(elapsed_ns)/1.0e6;
    const double per_pass=kernel_ms/double(passes);
    const auto result_hash=checksum(final);
    std::cout<<"MF_DRP_INT4_V2_SHARD shard="<<shard<<" dim="<<dim
             <<" rows="<<first<<".."<<(last-1)<<" passes="<<passes
             <<" full_baseline_ms="<<std::setprecision(9)<<baseline_ms
             <<" kernel_ms_per_pass="<<per_pass
             <<" checksum="<<result_hash<<" correctness=PASS packet_bytes="
             <<(fs::file_size(path))<<"\n";
    return 0;
}

struct PacketV2 {
    int dim=0, shard=0, shards=0, first=0, rows=0;
    std::uint64_t passes=0, elapsed_ns=0, start_ns=0, finish_ns=0, hash=0;
    double baseline_ms=0.0;
    Output values;
};

static PacketV2 read_shard_packet_v2(const fs::path& path) {
    std::ifstream in(path,std::ios::binary);
    if (!in) throw std::runtime_error("cannot open packet "+path.string());
    char magic[8]{};
    in.read(magic,sizeof(magic));
    const char expected[8]={'M','F','D','R','P','I','4','2'};
    if (!in || std::memcmp(magic,expected,sizeof(magic))!=0)
        throw std::runtime_error("invalid v2 shard packet magic: "+path.string());
    std::uint32_t version=0,dim=0,shard=0,shards=0,first=0,rows=0;
    PacketV2 p;
    read_binary_value(in,version); read_binary_value(in,dim);
    read_binary_value(in,shard); read_binary_value(in,shards);
    read_binary_value(in,first); read_binary_value(in,rows);
    read_binary_value(in,p.passes); read_binary_value(in,p.elapsed_ns);
    read_binary_value(in,p.start_ns); read_binary_value(in,p.finish_ns);
    read_binary_value(in,p.baseline_ms); read_binary_value(in,p.hash);
    if (version!=2 || dim<64 || dim>8192 || (dim&(dim-1))!=0 ||
        shards<2 || shards>16 || shard>=shards || dim%shards!=0 ||
        rows!=dim/shards || first!=dim*shard/shards || p.passes==0 ||
        p.elapsed_ns==0 || p.finish_ns<=p.start_ns || !(p.baseline_ms>0.0))
        throw std::runtime_error("invalid v2 shard packet metadata");
    p.dim=int(dim);p.shard=int(shard);p.shards=int(shards);p.first=int(first);p.rows=int(rows);
    p.values.resize(std::size_t(p.rows)*std::size_t(p.dim));
    for (auto& v:p.values) {
        std::int32_t compact=0;
        read_binary_value(in,compact);
        v=compact;
    }
    char extra=0;
    if (in.read(&extra,1)) throw std::runtime_error("unexpected trailing packet bytes");
    if (checksum(p.values)!=p.hash) throw std::runtime_error("v2 shard checksum mismatch");
    return p;
}

static int verify_v2(const char* directory,int expected_shards,int expected_dim) {
    if (expected_shards<2 || expected_shards>16 || expected_dim<64 ||
        expected_dim>8192 || (expected_dim&(expected_dim-1))!=0 ||
        expected_dim%expected_shards!=0) return 2;
    std::vector<PacketV2> packets;
    packets.reserve(expected_shards);
    Output assembled(std::size_t(expected_dim)*std::size_t(expected_dim));
    std::vector<bool> covered(std::size_t(expected_dim),false);
    for (int shard=0; shard<expected_shards; ++shard) {
        const fs::path path=fs::path(directory)/("worker-"+std::to_string(shard)+".bin");
        PacketV2 p=read_shard_packet_v2(path);
        if (p.dim!=expected_dim || p.shards!=expected_shards || p.shard!=shard)
            throw std::runtime_error("worker packet does not match selected shard slot");
        for (int r=0; r<p.rows; ++r) {
            const int global=p.first+r;
            if (covered[std::size_t(global)]) throw std::runtime_error("duplicate output row");
            covered[std::size_t(global)]=true;
            std::copy_n(p.values.begin()+std::size_t(r)*std::size_t(expected_dim),
                        expected_dim,
                        assembled.begin()+std::size_t(global)*std::size_t(expected_dim));
        }
        packets.push_back(std::move(p));
    }
    for (bool value:covered) if (!value) throw std::runtime_error("missing output row");

    const Inputs x=make_inputs(expected_dim);
    const Output reference=gemm_scalar_packed(x);
    if (assembled!=reference) throw std::runtime_error("assembled result differs from scalar reference");

    std::uint64_t latest_start=0;
    std::uint64_t earliest_finish=std::numeric_limits<std::uint64_t>::max();
    int slowest=0;
    double slowest_ms=0.0;
    std::vector<double> baselines;
    for (std::size_t i=0;i<packets.size();++i) {
        const auto& p=packets[i];
        latest_start=std::max(latest_start,p.start_ns);
        earliest_finish=std::min(earliest_finish,p.finish_ns);
        const double per_pass=double(p.elapsed_ns)/1.0e6/double(p.passes);
        baselines.push_back(p.baseline_ms);
        if (per_pass>slowest_ms) { slowest_ms=per_pass;slowest=int(i); }
        std::cout<<"MF_DRP_V2_SHARD_VERIFIED shard="<<p.shard
                 <<" passes="<<p.passes<<" baseline_ms="<<std::setprecision(9)<<p.baseline_ms
                 <<" kernel_ms_per_pass="<<per_pass<<" packet_checksum="<<p.hash<<"\n";
    }
    std::sort(baselines.begin(),baselines.end());
    const double median_baseline=(baselines[1]+baselines[2])/2.0;
    const double matched_baseline=packets[std::size_t(slowest)].baseline_ms;
    const double speedup=matched_baseline/slowest_ms;
    const double efficiency=speedup/double(expected_shards);
    const auto final_hash=checksum(assembled);
    std::cout<<"MF_DRP_INT4_V2_REFERENCE=EXACT checksum="<<final_hash
             <<" dim="<<expected_dim<<" total_MACs="
             <<(std::uint64_t(expected_dim)*expected_dim*expected_dim)<<"\n";
    if (earliest_finish>latest_start)
        std::cout<<"MF_DRP_INT4_V2_COMMON_OVERLAP=PASS overlap_ns="
                 <<(earliest_finish-latest_start)<<"\n";
    else
        std::cout<<"MF_DRP_INT4_V2_COMMON_OVERLAP=NOT_MET\n";
    std::cout<<"MF_DRP_INT4_V2_SCALING slowest_shard="<<slowest
             <<" slowest_shard_ms_per_pass="<<slowest_ms
             <<" matched_single_host_full_ms="<<matched_baseline
             <<" median_single_host_full_ms="<<median_baseline
             <<" compute_only_speedup="<<speedup
             <<" parallel_efficiency="<<efficiency
             <<" distributed_full_matrices_per_second="<<(1000.0/slowest_ms)<<"\n";
    std::cout<<"MF_DRP_INT4_V2=PASS binary_packets=compact_int32\n";
    return 0;
}

int main(int argc,char** argv) {
    try {
        if (argc==7 && std::string(argv[1])=="worker")
            return worker_v2(std::atoi(argv[2]),std::atoi(argv[3]),std::atoi(argv[4]),
                             std::atoi(argv[5]),argv[6]);
        if (argc==5 && std::string(argv[1])=="verify")
            return verify_v2(argv[2],std::atoi(argv[3]),std::atoi(argv[4]));
        std::cerr<<"usage: distributed_int4_gemm_v2 worker <dim> <shard> <count> <duration_ms> <packet.bin>"
                 <<" | verify <directory> <count> <dim>\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr<<"MF-DRP v2 error: "<<e.what()<<"\n";
        return 12;
    }
}
