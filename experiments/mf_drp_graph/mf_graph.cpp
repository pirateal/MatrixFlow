// MatrixFlow graph front-end and portable scalar execution runtime.
// The descriptor is deliberately small and deterministic; native/AVX2 codegen
// can replace individual operators while preserving this execution contract.
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
namespace mfgraph {
enum class Kind { PackedFp4, SignedI4, I32, I64 };
enum class Op { Input, Nonlinear4, UnpackI4, MulI4, AddI32, ReduceI64 };
struct Node { std::string id; Op op{}; std::string a,b; int p0=0,p1=0; };
struct Value { Kind kind{}; std::vector<int64_t> data; };
struct Graph { std::vector<Node> nodes; std::string output; };
static uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x;
}
static int8_t signed4(uint32_t x) {
    x &= 15u; return int8_t(x < 8u ? int(x) : int(x)-16);
}
static uint16_t nonlinear_word(uint16_t word) {
    const unsigned a=word&15u,b=(word>>4)&15u,c=(word>>8)&15u,d=(word>>12)&15u;
    const unsigned y0=a,y1=(b^((a*5u+3u)&15u))&15u;
    const unsigned y2=(c^((b*7u+a+1u)&15u))&15u;
    const unsigned y3=(d^((c*3u+b*5u+9u)&15u))&15u;
    return uint16_t(y0|(y1<<4)|(y2<<8)|(y3<<12));
}
static bool checked_add_i64(int64_t a,int64_t b,int64_t &out) {
    if(b>0&&a>std::numeric_limits<int64_t>::max()-b)return false;
    if(b<0&&a<std::numeric_limits<int64_t>::min()-b)return false;
    out=a+b;return true;
}
static uint64_t checksum(const std::vector<int64_t>& values) {
    uint64_t h=1469598103934665603ull;
    for(int64_t x:values){uint64_t v=uint64_t(x);for(unsigned k=0;k<8;++k){h^=uint8_t(v>>(k*8));h*=1099511628211ull;}}
    return h;
}
static bool parse(std::istream& in,Graph& g,std::string& error) {
    std::string line;unsigned line_no=0;bool header=false,output_seen=false;
    std::unordered_map<std::string,Kind> symbols;
    while(std::getline(in,line)){
        ++line_no;const auto hash=line.find('#');if(hash!=std::string::npos)line.resize(hash);
        std::istringstream row(line);std::string op;if(!(row>>op))continue;
        if(!header){int version=0;std::string extra;
            if(op!="MFGRAPH"||!(row>>version)||version!=1||(row>>extra)){error="line "+std::to_string(line_no)+": expected MFGRAPH 1";return false;}
            header=true;continue;
        }
        if(op=="output"){std::string id,extra;
            if(output_seen||!(row>>id)||(row>>extra)||!symbols.count(id)){error="line "+std::to_string(line_no)+": invalid or forward output reference";return false;}
            g.output=id;output_seen=true;continue;
        }
        Node n;n.id="";std::string extra;Kind output_kind=Kind::PackedFp4;
        if(op=="input"){std::string count,seed;
            if(!(row>>n.id>>count>>seed)||(row>>extra)){error="line "+std::to_string(line_no)+": input syntax is input ID GROUPS SEED";return false;}
            try{n.p0=std::stoi(count);n.p1=std::stoi(seed);}catch(...){error="line "+std::to_string(line_no)+": invalid input integer";return false;}
            if(n.p0<1||n.p0>1048576){error="line "+std::to_string(line_no)+": input groups out of range";return false;}
            n.op=Op::Input;output_kind=Kind::PackedFp4;
        }else if(op=="nonlinear4"||op=="unpack_i4"||op=="reduce_i64"){
            if(!(row>>n.id>>n.a)||(row>>extra)){error="line "+std::to_string(line_no)+": unary operator syntax error";return false;}
            if(!symbols.count(n.a)){error="line "+std::to_string(line_no)+": unknown or forward input "+n.a;return false;}
            if(op=="nonlinear4"){if(symbols[n.a]!=Kind::PackedFp4){error="nonlinear4 requires packed_fp4";return false;}n.op=Op::Nonlinear4;output_kind=Kind::PackedFp4;}
            else if(op=="unpack_i4"){if(symbols[n.a]!=Kind::PackedFp4){error="unpack_i4 requires packed_fp4";return false;}n.op=Op::UnpackI4;output_kind=Kind::SignedI4;}
            else{if(symbols[n.a]!=Kind::I32){error="reduce_i64 requires i32 vector";return false;}n.op=Op::ReduceI64;output_kind=Kind::I64;}
        }else if(op=="mul_i4"){std::string factor;
            if(!(row>>n.id>>n.a>>factor)||(row>>extra)){error="line "+std::to_string(line_no)+": mul_i4 syntax is mul_i4 ID INPUT FACTOR";return false;}
            if(!symbols.count(n.a)||symbols[n.a]!=Kind::SignedI4){error="mul_i4 requires an earlier signed_i4 vector";return false;}
            try{n.p0=std::stoi(factor);}catch(...){error="invalid mul_i4 factor";return false;}
            if(n.p0< -8||n.p0>7){error="mul_i4 factor must be signed INT4";return false;}
            n.op=Op::MulI4;output_kind=Kind::I32;
        }else if(op=="add_i32"){
            if(!(row>>n.id>>n.a>>n.b)||(row>>extra)){error="line "+std::to_string(line_no)+": add_i32 syntax is add_i32 ID LEFT RIGHT";return false;}
            if(!symbols.count(n.a)||!symbols.count(n.b)||symbols[n.a]!=Kind::I32||symbols[n.b]!=Kind::I32){error="add_i32 requires two earlier i32 vectors";return false;}
            n.op=Op::AddI32;output_kind=Kind::I32;
        }else{error="line "+std::to_string(line_no)+": unsupported operator "+op;return false;}
        if(n.id.empty()||symbols.count(n.id)){error="line "+std::to_string(line_no)+": duplicate or empty node id";return false;}
        symbols.emplace(n.id,output_kind);g.nodes.push_back(n);
    }
    if(!header||!output_seen||g.nodes.empty()){error="graph needs a header, at least one node and one output";return false;}
    return true;
}
static bool execute(const Graph& g,Value& result,std::string& error) {
    std::unordered_map<std::string,Value> values;
    for(const Node& n:g.nodes){Value v;
        auto get=[&](const std::string& id)->const Value*{auto it=values.find(id);return it==values.end()?nullptr:&it->second;};
        const Value *a=nullptr,*b=nullptr;
        switch(n.op){
        case Op::Input:
            v.kind=Kind::PackedFp4;v.data.resize(size_t(n.p0));
            for(int i=0;i<n.p0;++i){uint16_t word=0;for(unsigned k=0;k<4;++k){
                uint32_t key=uint32_t(n.p1)^(uint32_t(i)*0x9e3779b9u)^(k*0x85ebca6bu);
                word|=uint16_t((hash32(key)>>28)&15u)<<(4*k);
            }v.data[size_t(i)]=word;}break;
        case Op::Nonlinear4:
            a=get(n.a);if(!a){error="missing runtime input "+n.a;return false;}
            v.kind=Kind::PackedFp4;v.data.reserve(a->data.size());for(int64_t x:a->data)v.data.push_back(nonlinear_word(uint16_t(x)));break;
        case Op::UnpackI4:
            a=get(n.a);if(!a){error="missing runtime input "+n.a;return false;}
            v.kind=Kind::SignedI4;v.data.reserve(a->data.size()*4);
            for(int64_t x:a->data) {
                for(unsigned k=0;k<4;++k) {
                    v.data.push_back(signed4(uint32_t(x)>>(4*k)));
                }
            }
            break;
        case Op::MulI4:
            a=get(n.a);if(!a){error="missing runtime input "+n.a;return false;}
            v.kind=Kind::I32;v.data.reserve(a->data.size());for(int64_t x:a->data)v.data.push_back(x*n.p0);break;
        case Op::AddI32:
            a=get(n.a);b=get(n.b);if(!a||!b||a->data.size()!=b->data.size()){error="add_i32 runtime shape mismatch";return false;}
            v.kind=Kind::I32;v.data.resize(a->data.size());
            for(size_t i=0;i<v.data.size();++i){int64_t sum=a->data[i]+b->data[i];
                if(sum<std::numeric_limits<int32_t>::min()||sum>std::numeric_limits<int32_t>::max()){error="i32 accumulator overflow";return false;}v.data[i]=sum;}break;
        case Op::ReduceI64:{
            a=get(n.a);if(!a){error="missing runtime input "+n.a;return false;}int64_t sum=0;
            for(int64_t x:a->data){int64_t next=0;if(!checked_add_i64(sum,x,next)){error="i64 reduction overflow";return false;}sum=next;}
            v.kind=Kind::I64;v.data={sum};break;}
        }
        values.emplace(n.id,std::move(v));
    }
    auto it=values.find(g.output);if(it==values.end()){error="output value missing";return false;}result=it->second;return true;
}
static const char* demo_graph=
    "MFGRAPH 1\ninput source 256 20261227\nnonlinear4 transformed source\n"
    "unpack_i4 symbols transformed\nmul_i4 gain_a symbols 3\nmul_i4 gain_b symbols 2\n"
    "add_i32 merge gain_a gain_b\nreduce_i64 total merge\noutput total\n";
static int selftest(){
    std::istringstream stream(demo_graph);Graph graph;std::string error;
    if(!parse(stream,graph,error)){std::cerr<<"graph parse failed: "<<error<<"\n";return 20;}
    Value result;if(!execute(graph,result,error)){std::cerr<<"graph execute failed: "<<error<<"\n";return 21;}
    int64_t expected=0;
    for(int i=0;i<256;++i){unsigned x[4]{};
        for(unsigned k=0;k<4;++k)x[k]=(hash32(uint32_t(20261227)^(uint32_t(i)*0x9e3779b9u)^(k*0x85ebca6bu))>>28)&15u;
        const unsigned y0=x[0],y1=(x[1]^((x[0]*5u+3u)&15u))&15u;
        const unsigned y2=(x[2]^((x[1]*7u+x[0]+1u)&15u))&15u,y3=(x[3]^((x[2]*3u+x[1]*5u+9u)&15u))&15u;
        expected+=5*(int(signed4(y0))+int(signed4(y1))+int(signed4(y2))+int(signed4(y3)));
    }
    if(result.kind!=Kind::I64||result.data.size()!=1||result.data[0]!=expected){std::cerr<<"graph scalar oracle mismatch\n";return 22;}
    const char* invalid_graphs[] = {
        "MFGRAPH 1\nnonlinear4 b a\ninput a 1 1\noutput b\n",
        "MFGRAPH 1\ninput x 1 2\nmul_i4 y x 3\noutput y\n",
        "MFGRAPH 1\ninput x 1 2\nunpack_i4 lanes x\nmul_i4 y lanes 8\noutput y\n"
    };
    for(const char* text:invalid_graphs) {
        std::istringstream bad(text);
        Graph invalid;
        std::string parse_error;
        if(parse(bad,invalid,parse_error)) {
            std::cerr<<"invalid graph was accepted\n";
            return 23;
        }
    }
    std::cout<<"MF_DRP_GRAPH nodes="<<graph.nodes.size()<<" input_groups=256 branches=2 join=1 output_i64="
             <<result.data[0]<<" checksum="<<checksum(result.data)<<" scalar_oracle=EXACT invalid_graph_rejected=PASS RESULT=PASS\n";
    return 0;
}
static int run_file(const char* path,const char* output_path){
    std::ifstream in(path);if(!in){std::cerr<<"cannot open graph: "<<path<<"\n";return 2;}
    Graph graph;std::string error;if(!parse(in,graph,error)){std::cerr<<"graph compile error: "<<error<<"\n";return 3;}
    Value result;if(!execute(graph,result,error)){std::cerr<<"graph runtime error: "<<error<<"\n";return 4;}
    const uint64_t sum=checksum(result.data);std::ofstream out(output_path);if(!out){std::cerr<<"cannot write result: "<<output_path<<"\n";return 5;}
    out<<"output "<<graph.output<<"\nkind "<<int(result.kind)<<"\ncount "<<result.data.size()<<"\nchecksum "<<sum<<"\n";
    for(size_t i=0;i<result.data.size();++i)out<<i<<" "<<result.data[i]<<"\n";
    std::cout<<"MF_DRP_GRAPH_EXEC nodes="<<graph.nodes.size()<<" output="<<graph.output<<" values="<<result.data.size()<<" checksum="<<sum<<" RESULT=PASS\n";
    return 0;
}
}
int main(int argc,char** argv){
    if(argc==2&&std::string(argv[1])=="graph-selftest")return mfgraph::selftest();
    if(argc==3&&std::string(argv[1])=="run")return mfgraph::run_file(argv[2],"graph-result.txt");
    if(argc==4&&std::string(argv[1])=="run")return mfgraph::run_file(argv[2],argv[3]);
    std::cerr<<"usage: mf_graph graph-selftest | run <graph.mfg> [output.txt]\n";return 1;
}
