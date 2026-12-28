#define _POSIX_C_SOURCE 200809L
#define main matrixflow_adapter_correctness_main
#include "matrixflow_tcg_fp4_adapter.c"
#undef main
#include <time.h>
static volatile uint64_t sink;
static double now_s(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return(double)t.tv_sec+(double)t.tv_nsec*1e-9;}
static uint64_t mix(uint64_t h,uint64_t x){h^=x+UINT64_C(0x9e3779b97f4a7c15)+(h<<6)+(h>>2);return h;}
static inline void fxor(const mf_word64*a,const mf_word64*b,mf_word64*out){for(unsigned i=0;i<64;i++)out->bit[i]=a->bit[i]^b->bit[i];}
static inline void fand(const mf_word64*a,const mf_word64*b,mf_word64*out){for(unsigned i=0;i<64;i++)out->bit[i]=a->bit[i]&b->bit[i];}
static inline void forr(const mf_word64*a,const mf_word64*b,mf_word64*out){for(unsigned i=0;i<64;i++)out->bit[i]=a->bit[i]|b->bit[i];}
static inline void fadd(const mf_word64*a,const mf_word64*b,mf_word64*out){
 uint64_t c=0;for(unsigned i=0;i<64;i++){uint64_t p=a->bit[i]^b->bit[i],g=a->bit[i]&b->bit[i];out->bit[i]=p^c;c=g|(p&c);}
}
static inline void fsub(const mf_word64*a,const mf_word64*b,mf_word64*out){
 uint64_t c=UINT64_MAX;for(unsigned i=0;i<64;i++){uint64_t nb=~b->bit[i],p=a->bit[i]^nb,g=a->bit[i]&nb;out->bit[i]=p^c;c=g|(p&c);}
}
static inline void fshl(const mf_word64*a,unsigned n,mf_word64*out){for(unsigned i=0;i<64;i++)out->bit[i]=i>=n?a->bit[i-n]:0;}
static inline void fshr(const mf_word64*a,unsigned n,mf_word64*out){for(unsigned i=0;i<64;i++)out->bit[i]=i+n<64?a->bit[i+n]:0;}
static inline void fult(const mf_word64*a,const mf_word64*b,mf_word64*out){
 uint64_t c=UINT64_MAX;for(unsigned i=0;i<64;i++){uint64_t nb=~b->bit[i],p=a->bit[i]^nb,g=a->bit[i]&nb;c=g|(p&c);}out->bit[0]=~c;
}
static inline void fne(const mf_word64*a,const mf_word64*b,mf_word64*out){uint64_t d=0;for(unsigned i=0;i<64;i++)d|=a->bit[i]^b->bit[i];out->bit[0]=d;}
static inline void fselect(const mf_word64*c,const mf_word64*y,const mf_word64*n,mf_word64*out){uint64_t m=c->bit[0];for(unsigned i=0;i<64;i++)out->bit[i]=(m&y->bit[i])|(~m&n->bit[i]);}
static inline void fused_block(mf_word64*r,mf_word64*mem,const mf_word64*input){
 r[0]=*mem;r[1]=*input;
 fadd(&r[0],&r[1],&r[2]);
 fxor(&r[1],&r[0],&r[3]);
 fshl(&r[2],3,&r[4]);
 fult(&r[2],&r[1],&r[5]);
 fselect(&r[5],&r[4],&r[3],&r[6]);
 fadd(&r[6],&r[2],&r[7]);
 fxor(&r[1],&r[7],&r[8]);
 fsub(&r[7],&r[8],&r[2]);
 forr(&r[2],&r[6],&r[3]);
 fand(&r[3],&r[8],&r[4]);
 fshr(&r[4],5,&r[6]);
 fne(&r[6],&r[7],&r[5]);
 fselect(&r[5],&r[6],&r[4],&r[8]);
 fadd(&r[8],&r[7],mem);
}
static void scalar_block(uint64_t*r,uint64_t*mem,const uint64_t*input){
 r[0]=*mem;r[1]=*input;
 r[2]=scalar(MF_ADD,r[0],r[1],0);r[3]=scalar(MF_XOR,r[1],r[0],0x5a5a);
 r[4]=scalar(MF_SHL,r[2],r[1],3);r[5]=scalar(MF_ULT,r[2],r[1],0);
 r[6]=r[5]?r[4]:r[3];r[7]=scalar(MF_ADD,r[6],r[2],0);
 r[8]=scalar(MF_XOR,r[1],r[7],0);r[2]=scalar(MF_SUB,r[7],r[8],0);
 r[3]=scalar(MF_OR,r[2],r[6],0);r[4]=scalar(MF_AND,r[3],r[8],0);
 r[6]=scalar(MF_SHR,r[4],r[2],5);r[5]=scalar(MF_NE,r[6],r[7],0);
 r[8]=r[5]?r[6]:r[4];*mem=scalar(MF_ADD,r[8],r[7],0);
}
static int profile(unsigned tiles,unsigned rounds){
 size_t n=(size_t)tiles*64;
 uint64_t *initial=calloc(n,8),*input=calloc(n,8),*smem=calloc(n,8),*sin=calloc(n,8),*out=calloc(n,8);
 mf_word64 *gmem=calloc(tiles,sizeof(*gmem)),*fmem=calloc(tiles,sizeof(*fmem)),*pin=calloc(tiles,sizeof(*pin));
 mf_word64 *gr=calloc((size_t)tiles*9,sizeof(*gr)),*fr=calloc((size_t)tiles*9,sizeof(*fr));
 if(!initial||!input||!smem||!sin||!out||!gmem||!fmem||!pin||!gr||!fr)return 0;
 uint64_t seed=UINT64_C(0x8d12e5a4c39b760f);
 for(size_t i=0;i<n;i++){initial[i]=rng(&seed);input[i]=rng(&seed);smem[i]=initial[i];sin[i]=input[i];}
 double p0=now_s();for(unsigned t=0;t<tiles;t++){pack64(&gmem[t],initial+(size_t)t*64);pack64(&fmem[t],initial+(size_t)t*64);pack64(&pin[t],input+(size_t)t*64);}double p1=now_s();
 double g0=now_s();for(unsigned r=0;r<rounds;r++)for(unsigned t=0;t<tiles;t++){mf_word64*rr=gr+(size_t)t*9;rr[0]=gmem[t];rr[1]=pin[t];eval64(MF_ADD,&rr[0],&rr[1],0,&rr[2]);eval64(MF_XOR,&rr[1],&rr[0],0x5a5a,&rr[3]);eval64(MF_SHL,&rr[2],&rr[1],3,&rr[4]);eval64(MF_ULT,&rr[2],&rr[1],0,&rr[5]);uint64_t m=rr[5].bit[0];for(unsigned i=0;i<64;i++)rr[6].bit[i]=(m&rr[4].bit[i])|(~m&rr[3].bit[i]);eval64(MF_ADD,&rr[6],&rr[2],0,&rr[7]);eval64(MF_XOR,&rr[1],&rr[7],0,&rr[8]);eval64(MF_SUB,&rr[7],&rr[8],0,&rr[2]);eval64(MF_OR,&rr[2],&rr[6],0,&rr[3]);eval64(MF_AND,&rr[3],&rr[8],0,&rr[4]);eval64(MF_SHR,&rr[4],&rr[2],5,&rr[6]);eval64(MF_NE,&rr[6],&rr[7],0,&rr[5]);m=rr[5].bit[0];for(unsigned i=0;i<64;i++)rr[8].bit[i]=(m&rr[6].bit[i])|(~m&rr[4].bit[i]);eval64(MF_ADD,&rr[8],&rr[7],0,&gmem[t]);}double g1=now_s();
 double f0=now_s();for(unsigned r=0;r<rounds;r++)for(unsigned t=0;t<tiles;t++)fused_block(fr+(size_t)t*9,&fmem[t],&pin[t]);double f1=now_s();
 double s0=now_s();for(unsigned r=0;r<rounds;r++)for(size_t i=0;i<n;i++){uint64_t rr[9];scalar_block(rr,&smem[i],&sin[i]);__asm__ __volatile__("" : "+m"(smem[i]) : : "memory");}double s1=now_s();
 double gu0=now_s();for(unsigned t=0;t<tiles;t++)unpack64(&gmem[t],out+(size_t)t*64);double gu1=now_s();
 uint64_t hg=UINT64_C(0xcbf29ce484222325),hf=hg,hs=hg;
 for(size_t i=0;i<n;i++)hg=mix(hg,out[i]);
 double fu0=now_s();for(unsigned t=0;t<tiles;t++)unpack64(&fmem[t],out+(size_t)t*64);double fu1=now_s();
 for(size_t i=0;i<n;i++)hf=mix(hf,out[i]);
 for(size_t i=0;i<n;i++){hs=mix(hs,smem[i]);}
 sink^=hg^hf^hs;
 double pack=p1-p0,gt=(g1-g0)+pack+(gu1-gu0),ft=(f1-f0)+pack+(fu1-fu0),st=s1-s0;int ok=hg==hs&&hf==hs;
 printf("{\"type\":\"fused_tcg_block\",\"tiles\":%u,\"rounds\":%u,\"lane_blocks\":%zu,\"pack_s\":%.9f,\"generic_fp4_s\":%.9f,\"fused_fp4_s\":%.9f,\"scalar_s\":%.9f,\"generic_speedup\":%.3f,\"fused_speedup\":%.3f,\"generic_checksum\":\"%016" PRIx64 "\",\"fused_checksum\":\"%016" PRIx64 "\",\"scalar_checksum\":\"%016" PRIx64 "\"}\n",tiles,rounds,n,pack,gt,ft,st,st/gt,st/ft,hg,hf,hs);
 free(initial);free(input);free(smem);free(sin);free(out);free(gmem);free(fmem);free(pin);free(gr);free(fr);return ok;
}
int main(void){puts("{\"type\":\"header\",\"method\":\"same TCG-like block: scalar C vs generic FP4 eval64 vs fused FP4 bit-plane primitives\"}");if(!profile(1,12000)||!profile(16,2500)||!profile(128,700)){fputs("fused TCG block checksum mismatch\n",stderr);return 1;}printf("{\"type\":\"summary\",\"status\":\"PASS\",\"sink\":\"%016" PRIx64 "\"}\n",(uint64_t)sink);return 0;}
