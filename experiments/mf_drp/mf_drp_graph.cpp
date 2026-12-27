// MatrixFlow Distributed Reconfigurable Processor: configurable graph runtime.
// Portable scalar backend and correctness reference for later SIMD implementations.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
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

static Tensor transform_row_fp4(const Tensor& input,std::size_t row) {
    if(row>=input.rows || input.cols%4!=0)
        throw std::runtime_error("FP4 row transform requires an in-range row and columns divisible by four");
    Tensor out; out.rows=1; out.cols=input.cols; out.values.resize(input.cols);
    const std::size_t base=row*input.cols;
    for(std::size_t c=0;c<input.cols;c+=4) {
        Four x{{input.values[base+c],input.values[base+c+1],
                input.values[base+c+2],input.values[base+c+3]}};
        const Four y=fp4_forward(x);
        for(std::size_t k=0;k<4;++k) out.values[c+k]=y.v[k];
    }
    return out;
}
static const Node& find_node_output(const Graph& g,const std::string& op,
                                    const std::string* input_name=nullptr) {
    const Node* found=nullptr;
    for(const Node& n:g.nodes) {
        if(n.op!=op) continue;
        if(input_name && n.a!=*input_name) continue;
        if(found) throw std::runtime_error("distributed graph expects one "+op+" node");
        found=&n;
    }
    if(!found) throw std::runtime_error("distributed graph is missing "+op+" node");
    return *found;
}
static void write_values(std::ostream& out,const std::vector<std::uint8_t>& values) {
    for(std::uint8_t v:values) out << unsigned(v) << ' ';
    out << '\n';
}
static std::vector<std::uint8_t> read_values(std::istream& in,std::size_t count,
                                             const std::string& label) {
    std::string section;
    if(!(in>>section) || section!=label)
        throw std::runtime_error("missing graph shard section "+label);
    std::vector<std::uint8_t> values(count);
    for(std::size_t i=0;i<count;++i) {
        unsigned value=0;
        if(!(in>>value) || value>15u)
            throw std::runtime_error("invalid FP4 value in graph shard section "+label);
        values[i]=static_cast<std::uint8_t>(value);
    }
    return values;
}
static int run_graph_shard(const std::string& graph_path,unsigned shard,
                           unsigned shard_count,const std::string& output_path,
                           std::uint64_t duration_ms=0) {
    const Graph g=parse_graph(graph_path);
    if(g.inputs.size()!=1) throw std::runtime_error("row-sharded graph v1 requires exactly one source tensor");
    if(shard_count==0 || shard_count>1024 || shard>=shard_count)
        throw std::runtime_error("invalid shard index/count");
    const Tensor& input=g.inputs.begin()->second;
    if(shard_count>input.rows || input.cols%4!=0)
        throw std::runtime_error("shard count must not exceed rows; FP4 row width must be divisible by four");
    const Node& fp4=find_node_output(g,"fp4_forward");
    const Node& mix=find_node_output(g,"cross_mix2d",&fp4.out);
    if(fp4.a!=g.inputs.begin()->first || fp4.b!="-" || mix.b!="-")
        throw std::runtime_error("row-sharded prefix must be input -> fp4_forward -> cross_mix2d");
    const std::size_t start=input.rows*shard/shard_count;
    const std::size_t end=input.rows*(shard+1)/shard_count;
    const std::size_t owned=end-start;
    const std::size_t halo_row=end%input.rows;
    if(duration_ms>60000) throw std::runtime_error("graph shard duration is capped at 60000 ms");
    Tensor nonlinear_part; nonlinear_part.rows=owned; nonlinear_part.cols=input.cols;
    nonlinear_part.values.resize(owned*input.cols);
    Tensor mixed_part; mixed_part.rows=owned; mixed_part.cols=input.cols;
    mixed_part.values.resize(owned*input.cols);
    const unsigned immediate=static_cast<unsigned>(mix.immediate)&15u;
    const auto compute_partition=[&](std::uint64_t pass_index) {
        // Rotate row traversal each pass. Every pass writes the same global row
        // positions, but the iteration order depends on pass_index so the
        // optimiser cannot replace the timed loop with one invariant pass.
        const std::size_t rotation=static_cast<std::size_t>(pass_index%owned);
        for(std::size_t step=0;step<owned;++step) {
            const std::size_t local=(step+rotation)%owned;
            const std::size_t row=start+local;
            const Tensor current=transform_row_fp4(input,row);
            const Tensor below=transform_row_fp4(input,(row+1)%input.rows);
            const std::size_t base=local*input.cols;
            for(std::size_t c=0;c<input.cols;++c) {
                nonlinear_part.values[base+c]=current.values[c];
                const unsigned here=current.values[c];
                const unsigned right=current.values[(c+1)%input.cols];
                const unsigned down=below.values[c];
                const unsigned nonlinear=(right*5u+down*3u+immediate+
                                          static_cast<unsigned>((row+c)&15u))&15u;
                mixed_part.values[base+c]=static_cast<std::uint8_t>((here^nonlinear)&15u);
            }
        }
    };
    const auto compute_start=std::chrono::steady_clock::now();
    const auto compute_deadline=compute_start+std::chrono::milliseconds(duration_ms);
    std::uint64_t compute_passes=0;
    volatile std::uint64_t work_checksum=1469598103934665603ull;
    do {
        compute_partition(compute_passes);
        // Consume this pass's output. The volatile update makes the repeated
        // transformation/checksum observable even in an -O3 build.
        const std::uint64_t pass_digest=checksum(nonlinear_part)^
            (checksum(mixed_part)+(compute_passes*0x9e3779b97f4a7c15ull));
        work_checksum=work_checksum^pass_digest;
        ++compute_passes;
    } while(duration_ms!=0 && std::chrono::steady_clock::now()<compute_deadline);
    const Tensor halo=transform_row_fp4(input,halo_row);
    std::ofstream out(output_path);
    if(!out) throw std::runtime_error("cannot write graph shard: "+output_path);
    out<<"MFDRP_GRAPH_SHARD 1\n"
       <<"shard "<<shard<<"\n"
       <<"shard_count "<<shard_count<<"\n"
       <<"global_rows "<<input.rows<<"\n"
       <<"columns "<<input.cols<<"\n"
       <<"start_row "<<start<<"\n"
       <<"owned_rows "<<owned<<"\n"
       <<"halo_row "<<halo_row<<"\n"
       <<"halo_columns "<<input.cols<<"\n"
       <<"input_checksum "<<checksum(input)<<"\n"
       <<"nonlinear_checksum "<<checksum(nonlinear_part)<<"\n"
       <<"mixed_checksum "<<checksum(mixed_part)<<"\n"
       <<"halo_checksum "<<checksum(halo)<<"\n"
       <<"nonlinear\n";
    write_values(out,nonlinear_part.values);
    out<<"mixed\n"; write_values(out,mixed_part.values);
    out<<"halo\n"; write_values(out,halo.values);
    std::cout<<"MF_DRP_GRAPH_SHARD shard="<<shard<<" shards="<<shard_count
             <<" rows="<<start<<".."<<(end-1)<<" halo_row="<<halo_row
             <<" halo_bytes="<<input.cols<<" payload_bytes="
             <<(2*owned*input.cols+input.cols)
             <<" nonlinear_checksum="<<checksum(nonlinear_part)
             <<" mixed_checksum="<<checksum(mixed_part)
             <<" compute_passes="<<compute_passes
             <<" duration_ms="<<duration_ms
             <<" work_checksum="<<static_cast<std::uint64_t>(work_checksum)
             <<" RESULT=PASS\n";
    return 0;
}
struct GraphShardPacket {
    unsigned shard{},shard_count{};
    std::size_t global_rows{},columns{},start_row{},owned_rows{},halo_row{},halo_columns{};
    std::uint64_t input_checksum{},nonlinear_checksum{},mixed_checksum{},halo_checksum{};
    std::vector<std::uint8_t> nonlinear,mixed,halo;
};
static GraphShardPacket read_graph_shard(const std::string& path) {
    std::ifstream in(path);
    if(!in) throw std::runtime_error("cannot open graph shard "+path);
    GraphShardPacket p;
    std::string magic; unsigned version=0;
    if(!(in>>magic>>version)||magic!="MFDRP_GRAPH_SHARD"||version!=1)
        throw std::runtime_error("invalid graph shard header: "+path);
    auto field=[&](const char* expected,auto& value) {
        std::string key;
        if(!(in>>key>>value)||key!=expected)
            throw std::runtime_error("invalid/missing "+std::string(expected)+" in "+path);
    };
    field("shard",p.shard); field("shard_count",p.shard_count);
    field("global_rows",p.global_rows); field("columns",p.columns);
    field("start_row",p.start_row); field("owned_rows",p.owned_rows);
    field("halo_row",p.halo_row); field("halo_columns",p.halo_columns);
    field("input_checksum",p.input_checksum);
    field("nonlinear_checksum",p.nonlinear_checksum);
    field("mixed_checksum",p.mixed_checksum); field("halo_checksum",p.halo_checksum);
    if(p.owned_rows==0 || p.global_rows==0 || p.columns==0 ||
       p.owned_rows>p.global_rows || p.columns>1'000'000 ||
       p.halo_columns!=p.columns || p.columns>16'000'000 ||
       p.owned_rows>16'000'000/p.columns)
        throw std::runtime_error("invalid graph shard dimensions: "+path);
    p.nonlinear=read_values(in,p.owned_rows*p.columns,"nonlinear");
    p.mixed=read_values(in,p.owned_rows*p.columns,"mixed");
    p.halo=read_values(in,p.halo_columns,"halo");
    Tensor n;n.rows=p.owned_rows;n.cols=p.columns;n.values=p.nonlinear;
    Tensor m;m.rows=p.owned_rows;m.cols=p.columns;m.values=p.mixed;
    Tensor h;h.rows=1;h.cols=p.halo_columns;h.values=p.halo;
    if(checksum(n)!=p.nonlinear_checksum || checksum(m)!=p.mixed_checksum ||
       checksum(h)!=p.halo_checksum)
        throw std::runtime_error("graph shard checksum mismatch: "+path);
    return p;
}
static int verify_graph_shards(const std::string& graph_path,
                               const std::string& directory,unsigned shard_count) {
    const Graph g=parse_graph(graph_path);
    if(g.inputs.size()!=1 || shard_count==0 || shard_count>1024)
        throw std::runtime_error("invalid graph/shard configuration");
    const Tensor& input=g.inputs.begin()->second;
    if(shard_count>input.rows || input.cols%4!=0)
        throw std::runtime_error("invalid shard count or FP4 row width");
    const Node& fp4=find_node_output(g,"fp4_forward");
    const Node& mix=find_node_output(g,"cross_mix2d",&fp4.out);
    if(fp4.a!=g.inputs.begin()->first || fp4.b!="-" || mix.b!="-")
        throw std::runtime_error("unsupported distributed graph prefix");
    Tensor nonlinear; nonlinear.rows=input.rows; nonlinear.cols=input.cols;
    nonlinear.values.resize(input.values.size());
    Tensor mixed; mixed.rows=input.rows; mixed.cols=input.cols;
    mixed.values.resize(input.values.size());
    std::vector<unsigned> row_coverage(input.rows,0);
    std::vector<GraphShardPacket> packets; packets.reserve(shard_count);
    std::uint64_t logical_payload=0,halo_payload=0;
    for(unsigned s=0;s<shard_count;++s) {
        const auto path=directory+"/shard-"+std::to_string(s)+".txt";
        GraphShardPacket p=read_graph_shard(path);
        const std::size_t expected_start=input.rows*s/shard_count;
        const std::size_t expected_end=input.rows*(s+1)/shard_count;
        if(p.shard!=s || p.shard_count!=shard_count ||
           p.global_rows!=input.rows || p.columns!=input.cols ||
           p.start_row!=expected_start || p.owned_rows!=expected_end-expected_start ||
           p.halo_row!=expected_end%input.rows || p.halo_columns!=input.cols ||
           p.input_checksum!=checksum(input))
            throw std::runtime_error("graph shard metadata mismatch: "+path);
        for(std::size_t local=0;local<p.owned_rows;++local) {
            const std::size_t global=p.start_row+local;
            if(++row_coverage[global]!=1)
                throw std::runtime_error("duplicate distributed graph row");
            const std::size_t dst=global*input.cols,src=local*input.cols;
            std::copy(p.nonlinear.begin()+static_cast<std::ptrdiff_t>(src),
                      p.nonlinear.begin()+static_cast<std::ptrdiff_t>(src+input.cols),
                      nonlinear.values.begin()+static_cast<std::ptrdiff_t>(dst));
            std::copy(p.mixed.begin()+static_cast<std::ptrdiff_t>(src),
                      p.mixed.begin()+static_cast<std::ptrdiff_t>(src+input.cols),
                      mixed.values.begin()+static_cast<std::ptrdiff_t>(dst));
        }
        logical_payload+=p.nonlinear.size()+p.mixed.size()+p.halo.size();
        halo_payload+=p.halo.size();
        packets.push_back(std::move(p));
    }
    for(unsigned count:row_coverage) if(count!=1)
        throw std::runtime_error("distributed graph has missing rows");
    for(const GraphShardPacket& p:packets) {
        const std::size_t base=p.halo_row*input.cols;
        for(std::size_t c=0;c<input.cols;++c)
            if(p.halo[c]!=nonlinear.values[base+c])
                throw std::runtime_error("halo mismatch at shard "+std::to_string(p.shard));
    }
    auto tensors=g.inputs;
    tensors[fp4.out]=std::move(nonlinear);
    tensors[mix.out]=std::move(mixed);
    std::vector<bool> done(g.nodes.size(),false);
    std::size_t remaining=0;
    for(std::size_t i=0;i<g.nodes.size();++i) {
        if(tensors.find(g.nodes[i].out)!=tensors.end()) done[i]=true;
        else ++remaining;
    }
    std::size_t executed=0;
    while(remaining) {
        bool progress=false;
        for(std::size_t i=0;i<g.nodes.size();++i) {
            if(done[i] || !ready(g.nodes[i],tensors)) continue;
            Tensor value=execute_node(g.nodes[i],tensors);
            tensors.emplace(g.nodes[i].out,std::move(value));
            done[i]=true;--remaining;++executed;progress=true;
        }
        if(!progress) throw std::runtime_error("unresolved dependency in graph suffix after shard reassembly");
    }
    const auto output=tensors.find(g.output);
    if(output==tensors.end()) throw std::runtime_error("distributed graph output was not produced");
    const Tensor serial=execute_graph(g).output;
    if(output->second.rows!=serial.rows || output->second.cols!=serial.cols ||
       output->second.values!=serial.values)
        throw std::runtime_error("distributed graph output differs from serial reference");
    std::cout<<"MF_DRP_DISTRIBUTED_GRAPH shards="<<shard_count
             <<" input_shape="<<input.rows<<"x"<<input.cols
             <<" halo_exchange_bytes="<<halo_payload
             <<" logical_artifact_payload_bytes="<<logical_payload
             <<" suffix_nodes="<<executed
             <<" output_shape="<<output->second.rows<<"x"<<output->second.cols
             <<" checksum="<<checksum(output->second)
             <<" halo_checks=PASS row_coverage=EXACT scalar_reference=EXACT RESULT=PASS\n";
    return 0;
}

}

int main(int argc,char** argv) {
    try {
        if (argc==3 && std::string(argv[1])=="selftest") return mfdrp::selftest(argv[2]);
        if (argc==3 && std::string(argv[1])=="run") return mfdrp::run(argv[2]);
        if (argc==6 && std::string(argv[1])=="shard")
            return mfdrp::run_graph_shard(argv[2],static_cast<unsigned>(std::stoul(argv[3])),
                                          static_cast<unsigned>(std::stoul(argv[4])),argv[5],0);
        if (argc==7 && std::string(argv[1])=="shard") {
            const auto duration=static_cast<std::uint64_t>(std::stoull(argv[6]));
            if(duration>60000) throw std::runtime_error("shard duration is capped at 60000 ms");
            return mfdrp::run_graph_shard(argv[2],static_cast<unsigned>(std::stoul(argv[3])),
                                          static_cast<unsigned>(std::stoul(argv[4])),argv[5],duration);
        }
        if (argc==5 && std::string(argv[1])=="distributed-verify")
            return mfdrp::verify_graph_shards(argv[2],argv[3],static_cast<unsigned>(std::stoul(argv[4])));
        std::cerr << "usage: mf_drp_graph selftest <graph.mfg> | run <graph.mfg> | shard <graph.mfg> <index> <count> <output> [duration_ms] | distributed-verify <graph.mfg> <dir> <count>\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "MF_DRP_GRAPH_ERROR: " << e.what() << "\n";
        return 2;
    }
}
