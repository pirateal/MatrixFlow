#define _POSIX_C_SOURCE 200809L
#define main matrixflow_adapter_correctness_main
#include "matrixflow_tcg_fp4_adapter.c"
#undef main
#include <time.h>

static volatile uint64_t sink;
static double now_s(void) {
 struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
 return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
static uint64_t mix(uint64_t h, uint64_t x) {
 h ^= x + UINT64_C(0x9e3779b97f4a7c15) + (h<<6) + (h>>2);
 return h;
}
static const mf_opcode ops[14] = {
 MF_MOV,MF_MOVI,MF_AND,MF_OR,MF_XOR,MF_ADD,MF_SUB,
 MF_SHL,MF_SHR,MF_SAR,MF_EQ,MF_NE,MF_ULT,MF_SLT
};
static int run_profile(unsigned tiles, unsigned reps) {
 uint64_t *a=calloc((size_t)tiles*64,sizeof(*a));
 uint64_t *b=calloc((size_t)tiles*64,sizeof(*b));
 uint64_t *out=calloc((size_t)tiles*64,sizeof(*out));
 mf_word64 *pa=calloc(tiles,sizeof(*pa)), *pb=calloc(tiles,sizeof(*pb)), *po=calloc(tiles,sizeof(*po));
 if(!a||!b||!out||!pa||!pb||!po) return 0;
 uint64_t seed=UINT64_C(0x54a91d2e73bc680f);
 for(size_t i=0;i<(size_t)tiles*64;i++){a[i]=rng(&seed);b[i]=rng(&seed);}
 for(unsigned t=0;t<tiles;t++){pack64(&pa[t],a+(size_t)t*64);pack64(&pb[t],b+(size_t)t*64);}
 double p0=now_s();
 for(unsigned r=0;r<reps;r++) for(unsigned t=0;t<tiles;t++){
  pack64(&pa[t],a+(size_t)t*64); pack64(&pb[t],b+(size_t)t*64);
 }
 double p1=now_s();
 double e0=now_s();
 uint64_t exec_hash=UINT64_C(0x84222325cbf29ce4);
 for(unsigned r=0;r<reps;r++) for(unsigned t=0;t<tiles;t++)
  for(unsigned o=0;o<14;o++) {
   eval64(ops[o],&pa[t],&pb[t],(o*7u+3u)&63u,&po[t]);
   uint64_t fold=0;
   for(unsigned bit=0;bit<64;bit++) fold ^= po[t].bit[bit];
   exec_hash=mix(exec_hash,fold);
  }
 sink ^= exec_hash;
 double e1=now_s();
 double u0=now_s();
 uint64_t h=UINT64_C(0xcbf29ce484222325);
 for(unsigned r=0;r<reps;r++) for(unsigned t=0;t<tiles;t++){
  for(unsigned o=0;o<14;o++){
   eval64(ops[o],&pa[t],&pb[t],(o*7u+3u)&63u,&po[t]);
   unpack64(&po[t],out+(size_t)t*64);
   for(unsigned l=0;l<64;l++) h=mix(h,out[(size_t)t*64+l]);
  }
 }
 double u1=now_s();
 double s0=now_s();
 uint64_t hs=UINT64_C(0xcbf29ce484222325);
 for(unsigned r=0;r<reps;r++) for(unsigned t=0;t<tiles;t++)
  for(unsigned o=0;o<14;o++) for(unsigned l=0;l<64;l++){
   uint64_t v=scalar(ops[o],a[(size_t)t*64+l],b[(size_t)t*64+l],(o*7u+3u)&63u);
   hs=mix(hs,v);
  }
 double s1=now_s();
 sink ^= h ^ hs;
 printf("{\"type\":\"benchmark\",\"tiles\":%u,\"repetitions\":%u,\"guest_values\":%llu,"
        "\"pack_seconds\":%.9f,\"execute_seconds\":%.9f,\"execute_plus_unpack_seconds\":%.9f,"
        "\"scalar_seconds\":%.9f,\"fp4_total_seconds\":%.9f,\"fp4_values_per_second_including_pack\":%.3f,"
        "\"scalar_values_per_second\":%.3f,\"fp4_checksum\":\"%016" PRIx64 "\",\"scalar_checksum\":\"%016" PRIx64 "\"}\n",
        tiles,reps,(unsigned long long)tiles*64*reps*14,
        p1-p0,e1-e0,u1-u0,s1-s0,(p1-p0)+(u1-u0),
        (double)tiles*64*reps*14/((p1-p0)+(u1-u0)),(double)tiles*64*reps*14/(s1-s0),h,hs);
 int ok=h==hs; free(a);free(b);free(out);free(pa);free(pb);free(po); return ok;
}
int main(void) {
 puts("{\"type\":\"benchmark_header\",\"method\":\"same 14-op mix; scalar C vs 64-lane FP4 bit-sliced; pack and unpack overhead reported\",\"clock\":\"CLOCK_MONOTONIC\"}");
 if(!run_profile(1,2000) || !run_profile(16,500) || !run_profile(128,100)) {
  fputs("benchmark checksum mismatch or allocation failure\n",stderr); return 1;
 }
 printf("{\"type\":\"benchmark_summary\",\"sink\":\"%016" PRIx64 "\",\"status\":\"PASS\"}\n",(uint64_t)sink);
 return 0;
}
