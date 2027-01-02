#define _POSIX_C_SOURCE 200809L
#define main matrixflow_adapter_standalone_main
#include "../../emulator_overlay/matrixflow_tcg_fp4_adapter.c"
#undef main
#include <time.h>

static uint64_t next_value(uint64_t *state) {
    uint64_t x=*state; x^=x>>12; x^=x<<25; x^=x>>27;
    *state=x; return x*UINT64_C(2685821657736338717);
}
static uint64_t ns_now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC,&t)!=0) return 0;
    return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}
static void apply(mf_opcode op,const mf_word64 *a,unsigned imm,mf_word64 *o) {
    eval64(op,a,a,imm,o);
}
static uint64_t hash_words(const uint64_t *v) {
    uint64_t h=UINT64_C(1469598103934665603);
    for(unsigned i=0;i<LANES;i++){h^=v[i];h*=UINT64_C(1099511628211);}
    return h;
}
int main(int argc,char **argv) {
    unsigned rounds=20000;
    if(argc==3 && strcmp(argv[1],"--rounds")==0) rounds=(unsigned)strtoul(argv[2],0,10);
    else if(argc!=1) return 2;
    if(!rounds || rounds>200000) return 2;
    if(!check_luts() || !check_ops(64)) return 1;
    uint64_t seed=UINT64_C(0x4d465f36344c414e), scalar[LANES], actual[LANES];
    for(unsigned i=0;i<LANES;i++) scalar[i]=next_value(&seed);
    uint64_t start=ns_now();
    for(unsigned r=0;r<rounds;r++) for(unsigned i=0;i<LANES;i++) {
        uint64_t x=scalar[i]; x^=x<<13; x^=x>>7; x^=x<<17; scalar[i]=x;
    }
    uint64_t scalar_ns=ns_now()-start;
    uint64_t input[LANES]; seed=UINT64_C(0x4d465f36344c414e);
    for(unsigned i=0;i<LANES;i++) input[i]=next_value(&seed);
    mf_word64 x,t0,t1,t2;
    pack64(&x,input);
    start=ns_now();
    for(unsigned r=0;r<rounds;r++) {
        apply(MF_SHL,&x,13,&t0); apply(MF_XOR,&x,0,&t1); /* overwritten below */
        apply(MF_XOR,&x,0,&t1);
        apply(MF_SHR,&t1,7,&t2);
        apply(MF_XOR,&t1,0,&x); /* preserve an explicit dependency */
        apply(MF_SHL,&x,17,&t0);
        apply(MF_XOR,&x,0,&t1);
        x=t1;
    }
    uint64_t fabric_ns=ns_now()-start;
    unpack64(&x,actual);
    /* Independent scalar reference from the same initial lane values. */
    for(unsigned i=0;i<LANES;i++) scalar[i]=input[i];
    for(unsigned r=0;r<rounds;r++) for(unsigned i=0;i<LANES;i++) {
        uint64_t v=scalar[i]; v^=v<<13; v^=v>>7; v^=v<<17; scalar[i]=v;
    }
    for(unsigned i=0;i<LANES;i++) if(actual[i]!=scalar[i]) {
        fprintf(stderr,"LANE_DIFF_FAIL lane=%u got=%016" PRIx64 " expected=%016" PRIx64 "\\n",i,actual[i],scalar[i]); return 1;
    }
    printf("MATRIXFLOW_64_LANE_INDEPENDENT_PASS lanes=%u rounds=%u hash=%016" PRIx64 "\\n",LANES,rounds,hash_words(actual));
    printf("MATRIXFLOW_64_LANE_TIMING scalar_ns=%" PRIu64 " bit_sliced_ns=%" PRIu64 " ratio=%.4f\\n",
      scalar_ns,fabric_ns,(double)scalar_ns/(double)fabric_ns);
    printf("MATRIXFLOW_64_LANE_SCOPE independent_inputs=yes independent_outputs=yes os_threads=1 cpu_parallelism=not_claimed\\n");
    return 0;
}
