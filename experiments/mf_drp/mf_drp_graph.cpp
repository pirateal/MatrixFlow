// MatrixFlow Distributed Reconfigurable Processor: configurable graph runtime.
// Portable scalar backend and correctness reference for later SIMD implementations.
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mfdrp {
struct Tensor {
    std::size_t rows{};
    std::size_t cols{};
    std::vector<std::uint8_t> values;
};
struct Node {
    std::string id, op, a, b, out;
    int immediate{};
};
struct Graph {
    std::unordered_map<std::string, Tensor> inputs;
    std::vector<Node> nodes;
    std::string output;
};

static std::uint32_t hash32(std::uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
static std::uint8_t nibble_source(std::size_t index, std::uint32_t seed) {
    const auto x = static_cast<std::uint32_t>(index) * 0x9e3779b9u ^ seed;
    return static_cast<std::uint8_t>((hash32(x) >> 28) & 15u);
}
struct Four { std::uint8_t v[4]{}; };
static Four fp4_forward(const Four& x) {
    Four y{};
    const unsigned a=x.v[0], b=x.v[1], c=x.v[2], d=x.v[3];
    y.v[0]=static_cast<std::uint8_t>(a);
    y.v[1]=static_cast<std::uint8_t>((b ^ ((a*5u+3u)&15u))&15u);
    y.v[2]=static_cast<std::uint8_t>((c ^ ((b*7u+a+1u)&15u))&15u);
    y.v[3]=static_cast<std::uint8_t>((d ^ ((c*3u+b*5u+9u)&15u))&15u);
    return y;
}
static Four fp4_inverse(const Four& y) {
    Four x{};
    const unsigned a=y.v[0];
    const unsigned b=(y.v[1] ^ ((a*5u+3u)&15u))&15u;
    const unsigned c=(y.v[2] ^ ((b*7u+a+1u)&15u))&15u;
    const unsigned d=(y.v[3] ^ ((c*3u+b*5u+9u)&15u))&15u;
    x.v[0]=static_cast<std::uint8_t>(a);
    x.v[1]=static_cast<std::uint8_t>(b);
    x.v[2]=static_cast<std::uint8_t>(c);
    x.v[3]=static_cast<std::uint8_t>(d);
    return x;
}

static Graph parse_graph(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open graph: " + path);
    Graph g;
    std::string line;
    int line_no=0;
    bool header=false;
    std::unordered_set<std::string> node_ids, tensor_names;
    while (std::getline(in,line)) {
        ++line_no;
        const auto comment=line.find('#');
        if (comment!=std::string::npos) line.erase(comment);
        std::istringstream ss(line);
        std::string kind;
        if (!(ss >> kind)) continue;
        if (!header) {
            std::string version, extra;
            if (kind!="MFLATTICE" || !(ss>>version) || version!="1" || (ss>>extra))
                throw std::runtime_error("line " + std::to_string(line_no) + ": expected MFLATTICE 1");
            header=true;
            continue;
        }
        if (kind=="tensor") {
            std::string name, extra;
            std::size_t rows=0, cols=0;
            std::uint32_t seed=0;
            if (!(ss>>name>>rows>>cols>>seed) || (ss>>extra) || rows==0 || cols==0)
                throw std::runtime_error("line " + std::to_string(line_no) + ": malformed tensor declaration");
            if (rows > 1'000'000 || cols > 1'000'000 || rows > 16'000'000 / cols)
                throw std::runtime_error("line " + std::to_string(line_no) + ": tensor too large");
            if (!tensor_names.insert(name).second)
                throw std::runtime_error("line " + std::to_string(line_no) + ": duplicate tensor name " + name);
            Tensor t;
            t.rows=rows; t.cols=cols;
            t.values.resize(rows*cols);
            for (std::size_t i=0;i<t.values.size();++i) t.values[i]=nibble_source(i,seed);
            g.inputs.emplace(name,std::move(t));
        } else if (kind=="node") {
            Node n;
            std::string extra;
            if (!(ss>>n.id>>n.op>>n.a>>n.b>>n.out>>n.immediate) || (ss>>extra))
                throw std::runtime_error("line " + std::to_string(line_no) + ": malformed node; expected node id op input_a input_b output immediate");
            if (!node_ids.insert(n.id).second)
                throw std::runtime_error("line " + std::to_string(line_no) + ": duplicate node id " + n.id);
            if (!tensor_names.insert(n.out).second)
                throw std::runtime_error("line " + std::to_string(line_no) + ": tensor already defined " + n.out);
            g.nodes.push_back(std::move(n));
        } else if (kind=="output") {
            std::string extra;
            if (!g.output.empty() || !(ss>>g.output) || (ss>>extra) || g.output=="-")
                throw std::runtime_error("line " + std::to_string(line_no) + ": expected exactly one output declaration");
        } else {
            throw std::runtime_error("line " + std::to_string(line_no) + ": unknown declaration " + kind);
        }
    }
    if (!header) throw std::runtime_error("empty graph or missing MFLATTICE 1 header");
    if (g.output.empty()) throw std::runtime_error("graph must declare exactly one output tensor");
    return g;
}
static bool ready(const Node& n, const std::unordered_map<std::string,Tensor>& tensors) {
    return tensors.find(n.a)!=tensors.end() && (n.b=="-" || tensors.find(n.b)!=tensors.end());
}

static Tensor execute_node(const Node& n, const std::unordered_map<std::string,Tensor>& tensors) {
    const auto ia=tensors.find(n.a);
    if (ia==tensors.end()) throw std::runtime_error("node " + n.id + " missing input " + n.a);
    const Tensor& a=ia->second;
    const bool binary=(n.op=="xor" || n.op=="add");
    if (binary && n.b=="-") throw std::runtime_error("node " + n.id + " requires a second input");
    if (!binary && n.b!="-") throw std::runtime_error("node " + n.id + " has an unexpected second input");
    Tensor out;
    auto need_same_shape=[&](const Tensor& b) {
        if (a.rows!=b.rows || a.cols!=b.cols)
            throw std::runtime_error("node " + n.id + " requires matching tensor shapes");
    };
    const auto imm=static_cast<std::uint8_t>(n.immediate & 15);
    if (n.op=="fp4_forward" || n.op=="fp4_inverse") {
        if (a.values.size()%4!=0)
            throw std::runtime_error("node " + n.id + " FP4 transform requires a multiple of four nibbles");
        out.rows=a.rows; out.cols=a.cols; out.values.resize(a.values.size());
        for (std::size_t i=0;i<a.values.size();i+=4) {
            Four x{{a.values[i],a.values[i+1],a.values[i+2],a.values[i+3]}};
            const Four y=n.op=="fp4_forward" ? fp4_forward(x) : fp4_inverse(x);
            for (int k=0;k<4;++k) out.values[i+static_cast<std::size_t>(k)]=y.v[k];
        }
    } else if (n.op=="transpose2d") {
        out.rows=a.cols; out.cols=a.rows; out.values.resize(a.values.size());
        for (std::size_t r=0;r<a.rows;++r)
            for (std::size_t c=0;c<a.cols;++c)
                out.values[c*out.cols+r]=a.values[r*a.cols+c];
    } else if (n.op=="cross_mix2d") {
        out.rows=a.rows; out.cols=a.cols; out.values.resize(a.values.size());
        for (std::size_t r=0;r<a.rows;++r) for (std::size_t c=0;c<a.cols;++c) {
            const auto here=a.values[r*a.cols+c];
            const auto right=a.values[r*a.cols+((c+1)%a.cols)];
            const auto down=a.values[((r+1)%a.rows)*a.cols+c];
            const unsigned nonlinear=(unsigned(right)*5u + unsigned(down)*3u +
                                      unsigned(imm) + unsigned((r+c)&15u)) & 15u;
            out.values[r*a.cols+c]=static_cast<std::uint8_t>((unsigned(here)^nonlinear)&15u);
        }
    } else if (n.op=="xor_const" || n.op=="add_const" || n.op=="mul_const") {
        out.rows=a.rows; out.cols=a.cols; out.values.resize(a.values.size());
        std::size_t i=0;
#if defined(__AVX2__)
        if (n.op=="xor_const" || n.op=="add_const") {
            const __m256i mask=_mm256_set1_epi8(0x0f);
            const __m256i constant=_mm256_set1_epi8(static_cast<char>(imm));
            for (;i+32<=a.values.size();i+=32) {
                const __m256i x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.values.data()+i));
                const __m256i y=n.op=="xor_const" ? _mm256_xor_si256(x,constant) : _mm256_add_epi8(x,constant);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.values.data()+i),_mm256_and_si256(y,mask));
            }
        }
#endif
        for (;i<a.values.size();++i) {
            const unsigned v=a.values[i];
            if (n.op=="xor_const") out.values[i]=static_cast<std::uint8_t>((v^imm)&15u);
            else if (n.op=="add_const") out.values[i]=static_cast<std::uint8_t>((v+imm)&15u);
            else out.values[i]=static_cast<std::uint8_t>((v*imm)&15u);
        }
    } else if (binary) {
        const auto ib=tensors.find(n.b);
        if (ib==tensors.end()) throw std::runtime_error("node " + n.id + " missing second input " + n.b);
        need_same_shape(ib->second);
        out.rows=a.rows; out.cols=a.cols; out.values.resize(a.values.size());
        std::size_t i=0;
#if defined(__AVX2__)
        const __m256i mask=_mm256_set1_epi8(0x0f);
        for (;i+32<=a.values.size();i+=32) {
            const __m256i x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.values.data()+i));
            const __m256i y=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ib->second.values.data()+i));
            const __m256i z=n.op=="xor" ? _mm256_xor_si256(x,y) : _mm256_add_epi8(x,y);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.values.data()+i),_mm256_and_si256(z,mask));
        }
#endif
        for (;i<a.values.size();++i) {
            const unsigned x=a.values[i], y=ib->second.values[i];
            out.values[i]=static_cast<std::uint8_t>((n.op=="xor" ? (x^y) : (x+y))&15u);
        }
    } else {
        throw std::runtime_error("node " + n.id + " has unsupported operation " + n.op);
    }
    return out;
}
static std::uint64_t checksum(const Tensor& t) {
    std::uint64_t h=1469598103934665603ull;
    auto mix=[&](std::uint64_t v){ h^=v; h*=1099511628211ull; };
    mix(t.rows); mix(t.cols);
    for (auto v:t.values) mix(v);
    return h;
}
struct RunResult { Tensor output; std::vector<std::string> schedule; };

static RunResult execute_graph(const Graph& g) {
    auto tensors=g.inputs;
    std::vector<bool> done(g.nodes.size(),false);
    RunResult result;
    std::size_t remaining=g.nodes.size();
    while (remaining) {
        bool progress=false;
        for (std::size_t i=0;i<g.nodes.size();++i) {
            if (done[i] || !ready(g.nodes[i],tensors)) continue;
            const Node& n=g.nodes[i];
            Tensor value=execute_node(n,tensors);
            tensors.emplace(n.out,std::move(value));
            done[i]=true; --remaining; progress=true;
            result.schedule.push_back(n.id+":"+n.op);
        }
        if (!progress) {
            std::ostringstream msg;
            msg << "graph has unresolved dependency or cycle; remaining nodes:";
            for (std::size_t i=0;i<g.nodes.size();++i) if (!done[i]) msg << " " << g.nodes[i].id;
            throw std::runtime_error(msg.str());
        }
    }
    const auto it=tensors.find(g.output);
    if (it==tensors.end()) throw std::runtime_error("declared output tensor not produced: " + g.output);
    result.output=it->second;
    return result;
}

static Tensor reference_graph() {
    // Independent explicit reference path for the checked-in demo graph.
    Tensor input; input.rows=16; input.cols=32; input.values.resize(input.rows*input.cols);
    for (std::size_t i=0;i<input.values.size();++i) input.values[i]=nibble_source(i,20261227u);
    Tensor nonlinear; nonlinear.rows=16; nonlinear.cols=32; nonlinear.values.resize(input.values.size());
    for (std::size_t i=0;i<input.values.size();i+=4) {
        Four x{{input.values[i],input.values[i+1],input.values[i+2],input.values[i+3]}};
        Four y=fp4_forward(x);
        for (int k=0;k<4;++k) nonlinear.values[i+static_cast<std::size_t>(k)]=y.v[k];
    }
    Tensor mixed; mixed.rows=16; mixed.cols=32; mixed.values.resize(nonlinear.values.size());
    for (std::size_t r=0;r<16;++r) for (std::size_t c=0;c<32;++c) {
        const unsigned here=nonlinear.values[r*32+c];
        const unsigned right=nonlinear.values[r*32+((c+1)%32)];
        const unsigned down=nonlinear.values[((r+1)%16)*32+c];
        const unsigned n=(right*5u+down*3u+3u+unsigned((r+c)&15u))&15u;
        mixed.values[r*32+c]=static_cast<std::uint8_t>((here^n)&15u);
    }
    Tensor rotated; rotated.rows=32; rotated.cols=16; rotated.values.resize(mixed.values.size());
    for (std::size_t r=0;r<16;++r) for (std::size_t c=0;c<32;++c)
        rotated.values[c*16+r]=mixed.values[r*32+c];
    Tensor transposed; transposed.rows=32; transposed.cols=16; transposed.values.resize(nonlinear.values.size());
    for (std::size_t r=0;r<16;++r) for (std::size_t c=0;c<32;++c)
        transposed.values[c*16+r]=nonlinear.values[r*32+c];
    Tensor keyed; keyed.rows=32; keyed.cols=16; keyed.values.resize(transposed.values.size());
    for (std::size_t i=0;i<keyed.values.size();++i)
        keyed.values[i]=static_cast<std::uint8_t>((transposed.values[i]^9u)&15u);
    Tensor biased; biased.rows=32; biased.cols=16; biased.values.resize(keyed.values.size());
    for (std::size_t i=0;i<biased.values.size();++i)
        biased.values[i]=static_cast<std::uint8_t>((keyed.values[i]+5u)&15u);
    Tensor summed; summed.rows=32; summed.cols=16; summed.values.resize(biased.values.size());
    for (std::size_t i=0;i<summed.values.size();++i)
        summed.values[i]=static_cast<std::uint8_t>((rotated.values[i]+biased.values[i])&15u);
    Tensor output; output.rows=32; output.cols=16; output.values.resize(summed.values.size());
    for (std::size_t i=0;i<output.values.size();++i)
        output.values[i]=static_cast<std::uint8_t>((summed.values[i]^rotated.values[i])&15u);
    return output;
}

static int selftest(const std::string& graph_path) {
    std::array<bool,65536> seen{};
    for (unsigned code=0;code<65536;++code) {
        Four x{{static_cast<std::uint8_t>(code&15u),static_cast<std::uint8_t>((code>>4)&15u),
                static_cast<std::uint8_t>((code>>8)&15u),static_cast<std::uint8_t>((code>>12)&15u)}};
        Four y=fp4_forward(x), z=fp4_inverse(y);
        for(int k=0;k<4;++k) if(z.v[k]!=x.v[k]) throw std::runtime_error("FP4 inverse mismatch");
        unsigned out=unsigned(y.v[0])|(unsigned(y.v[1])<<4)|(unsigned(y.v[2])<<8)|(unsigned(y.v[3])<<12);
        if(seen[out]) throw std::runtime_error("FP4 mapping collision");
        seen[out]=true;
    }
    const Graph g=parse_graph(graph_path);
    const RunResult r=execute_graph(g);
    const Tensor ref=reference_graph();
    if (r.output.rows!=ref.rows || r.output.cols!=ref.cols || r.output.values!=ref.values)
        throw std::runtime_error("graph output differs from independent scalar reference");
    if (r.schedule.size()!=g.nodes.size()) throw std::runtime_error("scheduler omitted graph nodes");
#if defined(__AVX2__)
    constexpr const char* backend="avx2-hybrid";
#else
    constexpr const char* backend="scalar";
#endif
    std::cout << "MF_DRP_GRAPH_SELFTEST backend=" << backend
              << " fp4_states=65536 permutation=PASS inverse=PASS"
              << " scheduled_nodes=" << r.schedule.size()
              << " output_shape=" << r.output.rows << "x" << r.output.cols
              << " exact_reference=PASS checksum=" << checksum(r.output) << "\n";
    std::cout << "MF_DRP_GRAPH_SCHEDULE";
    for (const auto& s:r.schedule) std::cout << " " << s;
    std::cout << "\n";
    return 0;
}
static int run(const std::string& graph_path) {
    const Graph g=parse_graph(graph_path);
    const RunResult r=execute_graph(g);
#if defined(__AVX2__)
    constexpr const char* backend="avx2-hybrid";
#else
    constexpr const char* backend="scalar";
#endif
    std::cout << "MF_DRP_GRAPH_RUN backend=" << backend << " nodes=" << r.schedule.size()
              << " output=" << g.output << " shape=" << r.output.rows << "x" << r.output.cols
              << " elements=" << r.output.values.size()
              << " checksum=" << checksum(r.output) << " RESULT=PASS\n";
    for (const auto& s:r.schedule) std::cout << "  " << s << "\n";
    return 0;
}
}

int main(int argc,char** argv) {
    try {
        if (argc==3 && std::string(argv[1])=="selftest") return mfdrp::selftest(argv[2]);
        if (argc==3 && std::string(argv[1])=="run") return mfdrp::run(argv[2]);
        std::cerr << "usage: mf_drp_graph selftest <graph.mfg> | run <graph.mfg>\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "MF_DRP_GRAPH_ERROR: " << e.what() << "\n";
        return 2;
    }
}
