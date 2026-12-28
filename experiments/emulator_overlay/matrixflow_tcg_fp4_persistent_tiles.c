#define _POSIX_C_SOURCE 200809L
#define main matrixflow_adapter_correctness_main
#include "matrixflow_tcg_fp4_adapter.c"
#undef main
#include <time.h>
static volatile uint64_t sink;
static double now_s(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return(double)t.tv_sec+(double)t.tv_nsec*1e-9;}
static uint64_t mix(uint64_t h,uint64_t x){h^=x+UINT64_C(0x9e3779b97f4a7c15)+(h<<6)+(h>>2);return h;}
static const mf_opcode chain_ops[]={MF_ADD,MF_XOR,MF_SHL,MF_SUB,MF_OR,MF_SAR,MF_AND,MF_ADD,MF_ULT,MF_XOR,MF_SHR,MF_ADD,MF_NE,MF_OR};
static const unsigned chain_imm[]={0,0,3,0,0,2,0,0,0,0,5,0,0,0};
static int profile(unsigned tiles,unsigned rounds){
 size_t n=(size_t)tiles*64;uint64_t *a=calloc(n,8),*b=calloc(n,8),*out=calloc(n,8);
 mf_word64 *pa=calloc(tiles,sizeof(*pa)),*pb=calloc(tiles,sizeof(*pb)),*x=calloc(tiles,sizeof(*x)),*y=calloc(tiles,sizeof(*y));
 if(!a||!b||!out||!pa||!pb||!x||!y)return 0;
 uint64_t seed=UINT64_C(0x739ac21d5e6b480f);
 for(size_t i=0;i<n;i++){a[i]=rng(&seed);b[i]=rng(&seed);}
 double p0=now_s();for(unsigned t=0;t<tiles;t++){pack64(&pa[t],a+(size_t)t*64);pack64(&pb[t],b+(size_t)t*64);}double p1=now_s();
 double f0=now_s();
 for(unsigned t=0;t<tiles;t++) x[t]=pa[t];
 for(unsigned r=0;r<rounds;r++)for(unsigned t=0;t<tiles;t++){
  mf_word64 *cur=&x[t],*next=&y[t];
  for(unsigned o=0;o<sizeof(chain_ops)/sizeof(chain_ops[0]);o++){
   eval64(chain_ops[o],cur,&pb[t],chain_imm[o],next);
   mf_word64 *tmp=cur;cur=next;next=tmp;
  }
  x[t]=*cur;
  __asm__ __volatile__("" : : "m"(x[t]) : "memory");
 }
 double f1=now_s();
 double u0=now_s();uint64_t hf=UINT64_C(0xcbf29ce484222325);
 for(unsigned t=0;t<tiles;t++){unpack64(&x[t],out+(size_t)t*64);for(unsigned l=0;l<64;l++)hf=mix(hf,out[(size_t)t*64+l]);}
 double u1=now_s();
 double s0=now_s();uint64_t hs=UINT64_C(0xcbf29ce484222325);
 for(size_t i=0;i<n;i++) out[i]=a[i];
 for(unsigned r=0;r<rounds;r++)for(size_t i=0;i<n;i++){
  uint64_t v=out[i];
  for(unsigned o=0;o<sizeof(chain_ops)/sizeof(chain_ops[0]);o++)v=scalar(chain_ops[o],v,b[i],chain_imm[o]);
  __asm__ __volatile__("" : "+r"(v));
  out[i]=v;
 }
 for(size_t i=0;i<n;i++)hs=mix(hs,out[i]);
 double s1=now_s();sink^=hf^hs;
 double fp4=(p1-p0)+(f1-f0)+(u1-u0),sc=s1-s0;
 printf("{\"type\":\"persistent_tile\",\"tiles\":%u,\"rounds\":%u,\"ops_per_value\":%u,\"values_per_round\":%zu,\"pack_s\":%.9f,\"kernel_s\":%.9f,\"unpack_s\":%.9f,\"fp4_total_s\":%.9f,\"scalar_total_s\":%.9f,\"fp4_Mvalues_s\":%.3f,\"scalar_Mvalues_s\":%.3f,\"scalar_over_fp4\":%.3f,\"fp4_checksum\":\"%016" PRIx64 "\",\"scalar_checksum\":\"%016" PRIx64 "\"}\n",
 tiles,rounds,(unsigned)(sizeof(chain_ops)/sizeof(chain_ops[0])),n,(p1-p0),(f1-f0),(u1-u0),fp4,sc,(double)n*rounds/fp4/1e6,(double)n*rounds/sc/1e6,fp4/sc,hf,hs);
 int ok=hf==hs;free(a);free(b);free(out);free(pa);free(pb);free(x);free(y);return ok;
}
int main(void){
 puts("{\"type\":\"header\",\"method\":\"pack once, run recurrent dependent 14-op chains across rounds in persistent bit-sliced tiles, unpack once; compare scalar C\",\"timing\":\"CLOCK_MONOTONIC\"}");
 if(!profile(1,20000)||!profile(16,4000)||!profile(128,1000)){fputs("persistent tile checksum mismatch or allocation failure\n",stderr);return 1;}
 printf("{\"type\":\"summary\",\"status\":\"PASS\",\"sink\":\"%016" PRIx64 "\"}\n",(uint64_t)sink);return 0;
}
