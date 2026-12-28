#define _POSIX_C_SOURCE 200809L
#define main matrixflow_adapter_correctness_main
#include "matrixflow_tcg_fp4_adapter.c"
#undef main
#include <time.h>
static volatile uint64_t sink;
static double now_s(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return(double)t.tv_sec+(double)t.tv_nsec*1e-9;}
static uint64_t mix(uint64_t h,uint64_t x){h^=x+UINT64_C(0x9e3779b97f4a7c15)+(h<<6)+(h>>2);return h;}
static const mf_opcode ops[]={MF_ADD,MF_XOR,MF_SHL,MF_SUB,MF_OR,MF_SAR,MF_AND,MF_ADD,MF_ULT,MF_XOR,MF_SHR,MF_ADD,MF_NE,MF_OR};
static const unsigned imm[]={0,0,3,0,0,2,0,0,0,0,5,0,0,0};
enum { ACCUMULATORS=4, OP_COUNT=sizeof(ops)/sizeof(ops[0]) };
static int profile(unsigned tiles,unsigned rounds){
 size_t n=(size_t)tiles*64, total=n*ACCUMULATORS, words=(size_t)tiles*ACCUMULATORS;
 uint64_t *a=calloc(total,8),*b=calloc(total,8),*out=calloc(total,8);
 mf_word64 *pa=calloc(words,sizeof(*pa)),*pb=calloc(words,sizeof(*pb)),*x=calloc(words,sizeof(*x)),*y=calloc(words,sizeof(*y));
 if(!a||!b||!out||!pa||!pb||!x||!y)return 0;
 uint64_t seed=UINT64_C(0x739ac21d5e6b480f);
 for(size_t i=0;i<total;i++){a[i]=rng(&seed);b[i]=rng(&seed);}
 double p0=now_s();
 for(unsigned k=0;k<ACCUMULATORS;k++)for(unsigned t=0;t<tiles;t++){
  size_t w=(size_t)k*tiles+t, off=(size_t)k*n+(size_t)t*64;
  pack64(&pa[w],a+off);pack64(&pb[w],b+off);
 }
 double p1=now_s(),f0=now_s();
 for(size_t w=0;w<words;w++)x[w]=pa[w];
 for(unsigned r=0;r<rounds;r++)for(unsigned t=0;t<tiles;t++)for(unsigned k=0;k<ACCUMULATORS;k++){
  size_t w=(size_t)k*tiles+t;mf_word64 *cur=&x[w],*next=&y[w];
  for(unsigned o=0;o<OP_COUNT;o++){eval64(ops[o],cur,&pb[w],imm[o],next);mf_word64 *tmp=cur;cur=next;next=tmp;}
  x[w]=*cur;__asm__ __volatile__("" : : "m"(x[w]) : "memory");
 }
 double f1=now_s(),u0=now_s();uint64_t hf=UINT64_C(0xcbf29ce484222325);
 for(unsigned k=0;k<ACCUMULATORS;k++)for(unsigned t=0;t<tiles;t++){
  size_t w=(size_t)k*tiles+t,off=(size_t)k*n+(size_t)t*64;
  unpack64(&x[w],out+off);for(unsigned l=0;l<64;l++)hf=mix(hf,out[off+l]);
 }
 double u1=now_s(),s0=now_s();uint64_t hs=UINT64_C(0xcbf29ce484222325);
 for(size_t i=0;i<total;i++)out[i]=a[i];
 for(unsigned r=0;r<rounds;r++)for(size_t i=0;i<total;i++){
  uint64_t v=out[i];for(unsigned o=0;o<OP_COUNT;o++)v=scalar(ops[o],v,b[i],imm[o]);
  __asm__ __volatile__("" : "+r"(v));out[i]=v;
 }
 for(size_t i=0;i<total;i++)hs=mix(hs,out[i]);
 double s1=now_s();sink^=hf^hs;
 double fp4=(p1-p0)+(f1-f0)+(u1-u0),sc=s1-s0;
 printf("{\"type\":\"multiaccum\",\"tiles\":%u,\"accumulators\":%u,\"rounds\":%u,\"ops_per_value\":%u,\"values_per_round\":%zu,\"pack_s\":%.9f,\"kernel_s\":%.9f,\"unpack_s\":%.9f,\"fp4_total_s\":%.9f,\"scalar_total_s\":%.9f,\"fp4_Mvalues_s\":%.3f,\"scalar_Mvalues_s\":%.3f,\"fp4_speedup\":%.3f,\"fp4_checksum\":\"%016" PRIx64 "\",\"scalar_checksum\":\"%016" PRIx64 "\"}\n",
 tiles,ACCUMULATORS,rounds,(unsigned)OP_COUNT,total,(p1-p0),(f1-f0),(u1-u0),fp4,sc,(double)total*rounds/fp4/1e6,(double)total*rounds/sc/1e6,sc/fp4,hf,hs);
 int ok=hf==hs;free(a);free(b);free(out);free(pa);free(pb);free(x);free(y);return ok;
}
int main(void){
 puts("{\"type\":\"header\",\"method\":\"four independent recurrent bit-sliced accumulators; each has a dependent 14-op chain; pack once and unpack once\"}");
 if(!profile(1,12000)||!profile(16,2500)||!profile(128,700)){fputs("multi-accumulator checksum mismatch or allocation failure\n",stderr);return 1;}
 printf("{\"type\":\"summary\",\"status\":\"PASS\",\"sink\":\"%016" PRIx64 "\"}\n",(uint64_t)sink);return 0;
}
