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
static inline void fadd(const mf_word64*a,const mf_word64*b,mf_word64*out){uint64_t c=0;for(unsigned i=0;i<64;i++){uint64_t p=a->bit[i]^b->bit[i],g=a->bit[i]&b->bit[i];out->bit[i]=p^c;c=g|(p&c);}}
static inline void fsub(const mf_word64*a,const mf_word64*b,mf_word64*out){uint64_t c=UINT64_MAX;for(unsigned i=0;i<64;i++){uint64_t nb=~b->bit[i],p=a->bit[i]^nb,g=a->bit[i]&nb;out->bit[i]=p^c;c=g|(p&c);}}
static inline void fshl(const mf_word64*a,unsigned n,mf_word64*out){for(unsigned i=0;i<64;i++)out->bit[i]=i>=n?a->bit[i-n]:0;}
static inline void fshr(const mf_word64*a,unsigned n,mf_word64*out){for(unsigned i=0;i<64;i++)out->bit[i]=i+n<64?a->bit[i+n]:0;}
static inline void fult(const mf_word64*a,const mf_word64*b,mf_word64*out){uint64_t c=UINT64_MAX;for(unsigned i=0;i<64;i++){uint64_t nb=~b->bit[i],p=a->bit[i]^nb,g=a->bit[i]&nb;c=g|(p&c);}out->bit[0]=~c;}
static inline void fne(const mf_word64*a,const mf_word64*b,mf_word64*out){uint64_t d=0;for(unsigned i=0;i<64;i++)d|=a->bit[i]^b->bit[i];out->bit[0]=d;}
static inline void fselect(const mf_word64*c,const mf_word64*y,const mf_word64*n,mf_word64*out){uint64_t m=c->bit[0];for(unsigned i=0;i<64;i++)out->bit[i]=(m&y->bit[i])|(~m&n->bit[i]);}
static inline void fused_array(mf_word64*r,mf_word64*mem,const mf_word64*input){
 r[0]=*mem;r[1]=*input;fadd(&r[0],&r[1],&r[2]);fxor(&r[1],&r[0],&r[3]);fshl(&r[2],3,&r[4]);fult(&r[2],&r[1],&r[5]);fselect(&r[5],&r[4],&r[3],&r[6]);fadd(&r[6],&r[2],&r[7]);fxor(&r[1],&r[7],&r[8]);fsub(&r[7],&r[8],&r[2]);forr(&r[2],&r[6],&r[3]);fand(&r[3],&r[8],&r[4]);fshr(&r[4],5,&r[6]);fne(&r[6],&r[7],&r[5]);fselect(&r[5],&r[6],&r[4],&r[8]);fadd(&r[8],&r[7],mem);
}
static inline void fused_local(mf_word64*mem,const mf_word64*input){
 mf_word64 a,b,x,y,z,sel,q,w,d,e,f,g,h;
 a=*mem;b=*input;
 fadd(&a,&b,&x);fxor(&b,&a,&y);fshl(&x,3,&z);fult(&x,&b,&sel);
 fselect(&sel,&z,&y,&q);fadd(&q,&x,&w);fxor(&b,&w,&d);fsub(&w,&d,&e);
 forr(&e,&q,&f);fand(&f,&d,&g);fshr(&g,5,&h);fne(&h,&w,&sel);
 fselect(&sel,&h,&g,&q);fadd(&q,&w,mem);
}
static void scalar_block(uint64_t*mem,const uint64_t*input){
 uint64_t a=*mem,b=*input,x=a+b,y=b^a,z=x<<3,sel=(x<b)?z:y;
 uint64_t q=sel+x,w=b^q,d=q-w,e=d|sel,f=e&w,g=f>>5;
 uint64_t h=(g!=q)?g:f;*mem=h+q;
}
static int profile(unsigned tiles,unsigned rounds){
 size_t n=(size_t)tiles*64;
 uint64_t *initial=calloc(n,8),*input=calloc(n,8),*smem=calloc(n,8),*sin=calloc(n,8),*out=calloc(n,8);
 mf_word64 *amem=calloc(tiles,sizeof(*amem)),*lmem=calloc(tiles,sizeof(*lmem)),*pin=calloc(tiles,sizeof(*pin));
 mf_word64 *scratch=calloc((size_t)tiles*9,sizeof(*scratch));
 if(!initial||!input||!smem||!sin||!out||!amem||!lmem||!pin||!scratch)return 0;
 uint64_t seed=UINT64_C(0x8d12e5a4c39b760f);
 for(size_t i=0;i<n;i++){initial[i]=rng(&seed);input[i]=rng(&seed);smem[i]=initial[i];sin[i]=input[i];}
 double p0=now_s();for(unsigned t=0;t<tiles;t++){pack64(&amem[t],initial+(size_t)t*64);pack64(&lmem[t],initial+(size_t)t*64);pack64(&pin[t],input+(size_t)t*64);}double p1=now_s();
 double a0=now_s();for(unsigned r=0;r<rounds;r++)for(unsigned t=0;t<tiles;t++)fused_array(scratch+(size_t)t*9,&amem[t],&pin[t]);double a1=now_s();
 double l0=now_s();for(unsigned r=0;r<rounds;r++)for(unsigned t=0;t<tiles;t++)fused_local(&lmem[t],&pin[t]);double l1=now_s();
 double s0=now_s();for(unsigned r=0;r<rounds;r++)for(size_t i=0;i<n;i++)scalar_block(&smem[i],&sin[i]);double s1=now_s();
 for(unsigned t=0;t<tiles;t++)unpack64(&amem[t],out+(size_t)t*64);
 uint64_t ha=UINT64_C(0xcbf29ce484222325),hl=ha,hs=ha;for(size_t i=0;i<n;i++)ha=mix(ha,out[i]);
 for(unsigned t=0;t<tiles;t++)unpack64(&lmem[t],out+(size_t)t*64);
 for(size_t i=0;i<n;i++)hl=mix(hl,out[i]);
 for(size_t i=0;i<n;i++)hs=mix(hs,smem[i]);
 sink^=ha^hl^hs;int ok=ha==hl&&hl==hs;
 double pack=p1-p0;double u0=now_s();for(unsigned t=0;t<tiles;t++)unpack64(&lmem[t],out+(size_t)t*64);double u1=now_s();double unpack=u1-u0;
 double at=(a1-a0)+pack+unpack,lt=(l1-l0)+pack+unpack,st=s1-s0;
 printf("{\"type\":\"cache_fused_block\",\"tiles\":%u,\"rounds\":%u,\"state_bytes_per_path\":%zu,\"pack_s\":%.9f,\"unpack_s\":%.9f,\"array_kernel_s\":%.9f,\"local_kernel_s\":%.9f,\"scalar_kernel_s\":%.9f,\"array_end_to_end_s\":%.9f,\"local_end_to_end_s\":%.9f,\"scalar_s\":%.9f,\"array_speedup\":%.3f,\"local_speedup\":%.3f,\"array_checksum\":\"%016" PRIx64 "\",\"local_checksum\":\"%016" PRIx64 "\",\"scalar_checksum\":\"%016" PRIx64 "\"}\n",tiles,rounds,sizeof(mf_word64)*tiles,pack,unpack,a1-a0,l1-l0,st,at,lt,st,st/at,st/lt,ha,hl,hs);
 free(initial);free(input);free(smem);free(sin);free(out);free(amem);free(lmem);free(pin);free(scratch);return ok;
}
int main(void){
 puts("{\"type\":\"header\",\"method\":\"cache-resident FP4 block: array scratch versus block-local temporaries versus scalar C\",\"scope\":\"software CPU bit-slicing; no physical reconfigurable logic\",\"profiles\":\"1x12000,16x2500,128x700\"}");
 if(!profile(1,12000)||!profile(16,2500)||!profile(128,700)){fputs("cache-fused checksum mismatch\n",stderr);return 1;}
 printf("{\"type\":\"summary\",\"status\":\"PASS\",\"sink\":\"%016" PRIx64 "\"}\n",(uint64_t)sink);return 0;
}