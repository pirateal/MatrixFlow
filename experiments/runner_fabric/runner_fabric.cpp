// MatrixFlow independent GitHub-runner fabric proof of concept.
// Workers exchange a common manifest and result shards through GitHub Actions artifacts.
// This is store-and-forward inter-runner communication, not direct TCP between hosted runners.
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <filesystem>

static constexpr int64_t N = 512;
static constexpr int WORKERS = 4;
static constexpr int SEED = 20261227;

static int a_value(int i, int j) { return ((i * 17 + j * 13 + SEED) % 31) - 15; }
static int x_value(int j) { return ((j * 7 + SEED) % 15) - 7; }
static int64_t row_dot(int i) {
    int64_t sum = 0;
    for (int j = 0; j < N; ++j) sum += int64_t(a_value(i, j)) * x_value(j);
    return sum;
}
static uint64_t mix(uint64_t h, uint64_t v) {
    h ^= v; h *= 1099511628211ull; return h;
}
static int worker(int id, const char* manifest) {
    std::ifstream m(manifest);
    int n=0, workers=0, seed=0;
    if (!(m >> n >> workers >> seed) || n != N || workers != WORKERS || seed != SEED) {
        std::cerr << "manifest invalid\n"; return 2;
    }
    // Split the reduction axis, not the output rows: every node computes a
    // partial result for every output row. Peers must exchange and reduce shards.
    const int start = int(N) * id / WORKERS;
    const int end = int(N) * (id + 1) / WORKERS;
    std::ofstream out("result.txt");
    if (!out) return 3;
    uint64_t checksum = 1469598103934665603ull;
    out << id << " " << start << " " << (end-start) << "\n";
    for (int i=0; i<N; ++i) {
        int64_t partial = 0;
        for (int j=start; j<end; ++j)
            partial += int64_t(a_value(i,j)) * x_value(j);
        checksum = mix(checksum, uint64_t(partial) ^ uint64_t(i));
        out << i << " " << partial << "\n";
    }
    out << "checksum " << checksum << "\n";
    std::cout << "worker=" << id << " columns=" << start << ".." << end-1
              << " partial_rows=" << N << " checksum=" << checksum << " status=PASS\n";
    return 0;
}
static int verify(const char* dir) {
    std::vector<std::vector<int64_t>> partial(WORKERS, std::vector<int64_t>(N, 0));
    for (int id=0; id<WORKERS; ++id) {
        const std::string path = std::string(dir) + "/worker-" + std::to_string(id) + "/result.txt";
        std::ifstream in(path);
        if (!in) { std::cerr << "missing shard " << id << "\n"; return 4; }
        int got_id, start, count;
        if (!(in >> got_id >> start >> count) || got_id != id ||
            start != int(N)*id/WORKERS || count != int(N)/WORKERS) return 5;
        uint64_t local = 1469598103934665603ull;
        for (int i=0; i<N; ++i) {
            int row; int64_t value;
            if (!(in >> row >> value) || row != i) return 6;
            partial[id][i] = value;
            local = mix(local, uint64_t(value) ^ uint64_t(i));
        }
        std::string label; uint64_t expected;
        if (!(in >> label >> expected) || label != "checksum" || expected != local) return 8;
    }
    uint64_t combined = 1469598103934665603ull;
    for (int i=0; i<N; ++i) {
        int64_t reduced = 0;
        for (int id=0; id<WORKERS; ++id) reduced += partial[id][i];
        if (reduced != row_dot(i)) {
            std::cerr << "reduction mismatch row=" << i << " got=" << reduced
                      << " expected=" << row_dot(i) << "\n"; return 7;
        }
        combined = mix(combined, uint64_t(reduced) ^ uint64_t(i));
    }
    std::cout << "fabric_workers=" << WORKERS << " rows_reduced=" << N
              << " partial_terms=" << (N*N) << " combined_checksum=" << combined
              << " exact_reference=PASS all_shards=PASS result=PASS\n";
    return 0;
}
int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "worker" && argc == 4)
        return worker(std::atoi(argv[2]), argv[3]);
    if (argc == 3 && std::string(argv[1]) == "verify") return verify(argv[2]);
    std::cerr << "usage: " << argv[0] << " worker <id> <manifest> | verify <artifact-dir>\n";
    return 1;
}
