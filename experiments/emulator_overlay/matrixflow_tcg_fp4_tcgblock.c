#define _POSIX_C_SOURCE 200809L
#define main matrixflow_adapter_correctness_main
#include "matrixflow_tcg_fp4_adapter.c"
#undef main
#include <time.h>
static volatile uint64_t sink;
static double now_s(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return(double)t.tv_sec+(double)t.tv_nsec*1e-9;}
static uint64_t mix(uint64_t h,uint64_t x){h^=x+UINT64_C(0x9e3779b97f4a7c15)+(h<<6)+(h>>2);return h;}
static void select64(const mf_word64 *cond,const mf_word64 *yes,const mf_word64 *no,mf_word64 *out){
 uint64_t m=cond->bit[0];for(unsigned i=0;i<64;i++)out->bit[i]=(m&yes->bit[i])|(~m&no->bit[i]);
}
static uint64_t select_scalar(uint64_t c,uint64_t y,uint64_t n){return c?y:n;}
static void fp4_block(mf_word64 *r,mf_word64 *mem,const mf_word64 *input){
 /* Small TCG-like block: loads, independent expressions, dependencies,
    comparisons, predicated selects, and a final memory store. */
 r[0]=*mem;                         /* load [mem] */
 r[1]=*input;                       /* load [input] */
 eval64(MF_ADD,&r[0],&r[1],0,&r[2]);
 eval64(MF_XOR,&r[1],&r[0],UINT32_C(0x5a5a),&r[3]);
 eval64(MF_SHL,&r[2],&r[1],3,&r[4]);
 eval64(MF_ULT,&r[2],&r[1],0,&r[5]);
 select64(&r[5],&r[4],&r[3],&r[6]);
 eval64(MF_ADD,&r[6],&r[2],0,&r[7]);
 eval64(MF_XOR,&r[1],&r[7],0,&r[8]);
 eval64(MF_SUB,&r[7],&r[8],0,&r[2]);
 eval64(MF_OR,&r[2],&r[6],0,&r[3]);
 eval64(MF_AND,&r[3],&r[8],0,&r[4]);
 eval64(MF_SHR,&r[4],&r[2],5,&r[6]);
 eval64(MF_NE,&r[6],&r[7],0,&r[5]);
 select64(&r[5],&r[6],&r[4],&r[8]);
 eval64(MF_ADD,&r[8],&r[7],0,mem); /* store [mem] */
}
static void scalar_block(uint64_t *r,uint64_t *mem,const uint64_t *input){
 r[0]=*mem;r[1]=*input;
 r[2]=scalar(MF_ADD,r[0],r[1],0);
 r[3]=scalar(MF_XOR,r[1],r[0],UINT32_C(0x5a5a));
 r[4]=scalar(MF_SHL,r[2],r[1],3);
 r[5]=scalar(MF_ULT,r[2],r[1],0);
 r[6]=select_scalar(r[5],r[4],r[3]);
 r[7]=scalar(MF_ADD,r[6],r[2],0);
 r[8]=scalar(MF_XOR,r[1],r[7],0);
 r[2]=scalar(MF_SUB,r[7],r[8],0);
 r[3]=scalar(MF_OR,r[2],r[6],0);
 r[4]=scalar(MF_AND,r[3],r[8],0);
 r[6]=scalar(MF_SHR,r[4],r[2],5);
 r[5]=scalar(MF_NE,r[6],r[7],0);
 r[8]=select_scalar(r[5],r[6],r[4]);
 *mem=scalar(MF_ADD,r[8],r[7],0);
}
static int profile(unsigned tiles,unsigned rounds){
 size_t n=(size_t)tiles*64;
 uint64_t *initial=calloc(n,8),*input=calloc(n,8),*scalar_mem=calloc(n,8),*scalar_input=calloc(n,8),*out=calloc(n,8);
 mf_word64 *mem=calloc(tiles,sizeof(*mem)),*pin=calloc(tiles,sizeof(*pin));
 mf_word64 *regs=calloc((size_t)tiles*9,sizeof(*regs));
 if(!initial||!input||!scalar_mem||!scalar_input||!out||!mem||!pin||!regs)return 0;
 uint64_t seed=UINT64_C(0x8d12e5a4c39b760f);
 for(size_t i=0;i<n;i++){initial[i]=rng(&seed);input[i]=rng(&seed);scalar_mem[i]=initial[i];scalar_input[i]=input[i];}
 double p0=now_s();
 for(unsigned t=0;t<tiles;t++){pack64(&mem[t],initial+(size_t)t*64);pack64(&pin[t],input+(size_t)t*64);}
 double p1=now_s(),f0=now_s();
 for(unsigned round=0;round<rounds;round++)for(unsigned t=0;t<tiles;t++){
  mf_word64 *r=regs+(size_t)t*9;fp4_block(r,&mem[t],&pin[t]);
  __asm__ __volatile__("" : : "m"(mem[t]) : "memory");
 }
 double f1=now_s(),u0=now_s();uint64_t hf=UINT64_C(0xcbf29ce484222325);
 for(unsigned t=0;t<tiles;t++){unpack64(&mem[t],out+(size_t)t*64);for(unsigned l=0;l<64;l++)hf=mix(hf,out[(size_t)t*64+l]);}
 double u1=now_s(),s0=now_s();
 for(unsigned round=0;round<rounds;round++)for(size_t i=0;i<n;i++){
  uint64_t r[9];scalar_block(r,&scalar_mem[i],&scalar_input[i]);
  __asm__ __volatile__("" : "+m"(scalar_mem[i]) : : "memory");
 }
 uint64_t hs=UINT64_C(0xcbf29ce484222325);for(size_t i=0;i<n;i++)hs=mix(hs,scalar_mem[i]);
 double s1=now_s();sink^=hf^hs;
 double fp4=(p1-p0)+(f1-f0)+(u1-u0),sc=s1-s0;
 printf("{\"type\":\"tcg_block\",\"tiles\":%u,\"rounds\":%u,\"lanes\":%zu,\"fp4_pack_s\":%.9f,\"fp4_kernel_s\":%.9f,\"fp4_unpack_s\":%.9f,\"fp4_total_s\":%.9f,\"scalar_total_s\":%.9f,\"fp4_Mblocks_s\":%.3f,\"scalar_Mblocks_s\":%.3f,\"fp4_speedup\":%.3f,\"fp4_checksum\":\"%016" PRIx64 "\",\"scalar_checksum\":\"%016" PRIx64 "\"}\n",
 tiles,rounds,n,(p1-p0),(f1-f0),(u1-u0),fp4,sc,(double)n*rounds/fp4/1e6,(double)n*rounds/sc/1e6,sc/fp4,hf,hs);
 int ok=hf==hs;free(initial);free(input);free(scalar_mem);free(scalar_input);free(out);free(mem);free(pin);free(regs);return ok;
}
int main(void){
 puts("{\"type\":\"header\",\"method\":\"persistent bit-sliced TCG-like block; two loads, arithmetic, compare, selects, temporary reuse, one store; scalar differential oracle\"}");
 if(!profile(1,12000)||!profile(16,2500)||!profile(128,700)){fputs("TCG-like block checksum mismatch or allocation failure\n",stderr);return 1;}
 printf("{\"type\":\"summary\",\"status\":\"PASS\",\"sink\":\"%016" PRIx64 "\"}\n",(uint64_t)sink);return 0;
}
