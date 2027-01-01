// MatrixFlow MSBG particle-to-block indexing microbenchmark.
// This is a controlled data-structure experiment, not a replacement for MSBG.
// Input block assignments are deterministic and synthetic; they reproduce the
// measured particle/block cardinalities, not MSBG's exact geometric distribution.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

using Clock = std::chrono::steady_clock;
static double seconds(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b-a).count();
}
static uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

int main(int argc, char** argv) try {
    const uint64_t n = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 66765241ULL;
    const int blocks = argc > 2 ? std::atoi(argv[2]) : 4096;
    const int active = argc > 3 ? std::atoi(argv[3]) : 477;
    const int threads = argc > 4 ? std::atoi(argv[4]) : 4;
    require(n > 0 && n < UINT32_MAX, "particle count must fit uint32 indices");
    require(blocks > 0 && active > 0 && active <= blocks, "invalid block counts");
    require(threads > 0, "threads must be positive");
    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    std::vector<uint16_t> particleBlock(static_cast<size_t>(n));
    std::vector<uint64_t> expected(static_cast<size_t>(blocks), 0);
    const auto gen0 = Clock::now();
    #pragma omp parallel for schedule(static)
    for (int64_t i=0; i<static_cast<int64_t>(n); ++i) {
        const uint64_t slot = mix64(static_cast<uint64_t>(i)) % static_cast<uint64_t>(active);
        particleBlock[static_cast<size_t>(i)] = static_cast<uint16_t>(slot);
    }
    for (uint64_t i=0; i<n; ++i) ++expected[particleBlock[static_cast<size_t>(i)]];
    const auto gen1 = Clock::now();

    std::cout << "particles=" << n << "\nblocks=" << blocks
              << "\nactive_blocks=" << active << "\nthreads=" << threads
              << "\ninput_generation_s=" << seconds(gen0,gen1)
              << "\ninput_bytes=" << n*sizeof(uint16_t) << "\n";

    // A: MSBG-inspired atomic head + per-particle linked-next representation.
    std::vector<std::atomic<uint32_t>> heads(static_cast<size_t>(blocks));
    for (auto& h : heads) h.store(0, std::memory_order_relaxed);
    std::vector<uint32_t> next(static_cast<size_t>(n), 0);
    auto a0=Clock::now();
    #pragma omp parallel for schedule(static)
    for (int64_t i=0; i<static_cast<int64_t>(n); ++i) {
        const uint32_t b=particleBlock[static_cast<size_t>(i)];
        const uint32_t old=heads[b].exchange(static_cast<uint32_t>(i+1), std::memory_order_relaxed);
        next[static_cast<size_t>(i)]=old;
    }
    auto a1=Clock::now();
    uint64_t linkedTotal=0;
    for(int b=0;b<blocks;++b) {
        uint32_t p=heads[b].load(std::memory_order_relaxed);
        uint64_t guard=0;
        while(p) {
            require(p<=n, "linked-list index out of range");
            p=next[p-1];
            ++linkedTotal;
            require(++guard<=n, "linked-list cycle detected");
        }
        require(guard==expected[b], "linked-list per-block count mismatch");
    }
    require(linkedTotal==n, "linked-list total mismatch");
    auto a2=Clock::now();
    std::cout << "atomic_linked_build_s=" << seconds(a0,a1)
              << "\natomic_linked_validate_s=" << seconds(a1,a2)
              << "\natomic_linked_bytes=" << (n*sizeof(uint32_t)+blocks*sizeof(uint32_t)) << "\n";

    // B: per-thread, per-block vectors, merged into a compact block-major array.
    const int t=threads;
    std::vector<std::vector<uint32_t>> local(static_cast<size_t>(t)*blocks);
    auto b0=Clock::now();
    #pragma omp parallel
    {
        const int tid=omp_get_thread_num();
        auto* row=&local[static_cast<size_t>(tid)*blocks];
        #pragma omp for schedule(static)
        for(int64_t i=0;i<static_cast<int64_t>(n);++i)
            row[particleBlock[static_cast<size_t>(i)]].push_back(static_cast<uint32_t>(i));
    }
    std::vector<uint64_t> offsets(static_cast<size_t>(blocks)+1,0);
    for(int b=0;b<blocks;++b) {
        uint64_t c=0;
        for(int tid=0;tid<t;++tid) c+=local[static_cast<size_t>(tid)*blocks+b].size();
        offsets[b+1]=offsets[b]+c;
    }
    std::vector<uint32_t> members(static_cast<size_t>(n));
    for(int b=0;b<blocks;++b) {
        uint64_t pos=offsets[b];
        for(int tid=0;tid<t;++tid) {
            const auto& v=local[static_cast<size_t>(tid)*blocks+b];
            std::copy(v.begin(),v.end(),members.begin()+static_cast<ptrdiff_t>(pos));
            pos+=v.size();
        }
        require(pos==offsets[b+1], "thread-local merge offset mismatch");
        require(pos-offsets[b]==expected[b], "thread-local per-block count mismatch");
    }
    require(offsets.back()==n, "thread-local total mismatch");
    auto b1=Clock::now();
    std::cout << "thread_local_build_merge_s=" << seconds(b0,b1)
              << "\nthread_local_validate=passed"
              << "\nthread_local_member_bytes=" << n*sizeof(uint32_t) << "\n";

    // C: two-pass count/prefix-sum/scatter into CSR-like contiguous block ranges.
    std::vector<uint64_t> counts(static_cast<size_t>(t)*blocks,0);
    auto c0=Clock::now();
    #pragma omp parallel
    {
        const int tid=omp_get_thread_num();
        auto* row=&counts[static_cast<size_t>(tid)*blocks];
        #pragma omp for schedule(static)
        for(int64_t i=0;i<static_cast<int64_t>(n);++i)
            ++row[particleBlock[static_cast<size_t>(i)]];
    }
    std::vector<uint64_t> csrOffsets(static_cast<size_t>(blocks)+1,0);
    for(int b=0;b<blocks;++b) {
        uint64_t c=0;
        for(int tid=0;tid<t;++tid) c+=counts[static_cast<size_t>(tid)*blocks+b];
        csrOffsets[b+1]=csrOffsets[b]+c;
    }
    std::vector<uint64_t> cursor(static_cast<size_t>(t)*blocks,0);
    for(int b=0;b<blocks;++b) {
        uint64_t pos=csrOffsets[b];
        for(int tid=0;tid<t;++tid) {
            const size_t k=static_cast<size_t>(tid)*blocks+b;
            cursor[k]=pos;
            pos+=counts[k];
        }
    }
    std::vector<uint32_t> csrMembers(static_cast<size_t>(n));
    #pragma omp parallel
    {
        const int tid=omp_get_thread_num();
        auto* cur=&cursor[static_cast<size_t>(tid)*blocks];
        #pragma omp for schedule(static)
        for(int64_t i=0;i<static_cast<int64_t>(n);++i) {
            const uint32_t b=particleBlock[static_cast<size_t>(i)];
            csrMembers[static_cast<size_t>(cur[b]++)]=static_cast<uint32_t>(i);
        }
    }
    for(int b=0;b<blocks;++b)
        require(csrOffsets[b+1]-csrOffsets[b]==expected[b], "CSR per-block count mismatch");
    require(csrOffsets.back()==n, "CSR total mismatch");
    auto c1=Clock::now();
    std::cout << "csr_count_prefix_scatter_s=" << seconds(c0,c1)
              << "\ncsr_validate=passed"
              << "\ncsr_member_bytes=" << n*sizeof(uint32_t)
              << "\ncsr_metadata_bytes=" << (counts.size()*sizeof(uint64_t)+csrOffsets.size()*sizeof(uint64_t))
              << "\n";

    // Identical block cardinalities are a minimum correctness check. Particle
    // order differs by strategy; this test does not compare MSBG voxel values.
    std::cout << "all_checks=passed\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 2;
}
