// Pass 15: end-to-end CPU cost, including byte <-> four-plane conversion.
#define main pass14_kernel_benchmark_main
#include "fp4_weighted_4d_mesh.cpp"
#undef main

static uint64_t sink_value=0;
static uint64_t checksum_scalar(const std::vector<Grid>&v){uint64_t s=0;for(const auto&g:v)for(uint8_t x:g)s=(s*1315423911u)^x;return s;}
static uint64_t checksum_bits(const std::vector<P4>&v){uint64_t s=0;for(const auto&p:v)for(U64 x:p)s=(s*1315423911u)^x;return s;}
int main(int argc,char**argv){
 int side=12,iters=8,reps=7;bool smoke=false;
 for(int i=1;i<argc;++i){std::string x=argv[i];if(x=="--smoke")smoke=true;else if(x=="--tiles"&&i+1<argc)side=std::atoi(argv[++i]);else if(x=="--iterations"&&i+1<argc)iters=std::atoi(argv[++i]);else if(x=="--repeats"&&i+1<argc)reps=std::atoi(argv[++i]);}
 if(smoke){side=2;iters=2;reps=3;}if(side<2||iters<1||reps<1)return 2;
 const int count=side*side*side*side;std::vector<Grid>gs(count),is(count);uint32_t seed=0x4d463432u;
 for(int q=0;q<count;++q)for(int i=0;i<64;++i){seed=seed*1664525u+1013904223u;gs[q][i]=(seed>>24)&15;seed=seed*1664525u+1013904223u;is[q][i]=(seed>>24)&15;}
 init_mul();Masks masks;
 auto scalar=[&](){auto out=run_scalar(gs,is,side,iters);sink_value^=checksum_scalar(out);};
 auto bitsliced=[&](){std::vector<P4>p(count),input(count);for(int q=0;q<count;++q){p[q]=enc(gs[q]);input[q]=enc(is[q]);}auto out=run_bits(p,input,side,iters,masks);std::vector<Grid>decoded(count);for(int q=0;q<count;++q)decoded[q]=dec(out[q]);sink_value^=checksum_scalar(decoded);};
 auto expected=run_scalar(gs,is,side,iters);
 std::vector<P4>p(count),input(count);for(int q=0;q<count;++q){p[q]=enc(gs[q]);input[q]=enc(is[q]);}
 auto result=run_bits(p,input,side,iters,masks);std::vector<Grid>decoded(count);for(int q=0;q<count;++q)decoded[q]=dec(result[q]);
 if(decoded!=expected){std::cerr<<"end-to-end output mismatch\n";return 3;}
 double scalar_ms=bench(scalar,reps),bitsliced_e2e_ms=bench(bitsliced,reps);
 std::cout<<std::fixed<<std::setprecision(6)
 <<" {\"topology\":\"weighted_heterogeneous_4d_torus_e2e\",\"tiles_per_axis\":"<<side
 <<",\"nodes\":"<<count*64<<",\"iterations\":"<<iters<<",\"exact_match\":true"
 <<",\"scalar_ms\":"<<scalar_ms<<",\"bitsliced_encode_compute_decode_ms\":"<<bitsliced_e2e_ms
 <<",\"end_to_end_speedup\":"<<scalar_ms/bitsliced_e2e_ms
 <<",\"state_bytes\":"<<count*32<<",\"byte_reference_state_bytes\":"<<count*64
 <<",\"checksum\":"<<sink_value<<"}\n";
}
