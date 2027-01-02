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
static void apply(mf_opcode op,const mf_word64 *a,const mf_word64 *b,unsigned imm,mf_word64 *o) {
    eval64(op,a,b,imm,o);
}
static uint64_t hash_words(const uint64_t *v) {
    uint64_t h=UINT64_C(1469598103934665603);
    for(unsigned i=0;i<LANES;i++){h^=v[i];h*=UINT64_C(1099511628211);}
    return h;
}
/* Fused three-stage xorshift dataflow, with no per-op clears. */
static void fused_xorshift64x64(const mf_word64 *in,mf_word64 *out) {
    mf_word64 t1,t2;
    for(unsigned i=0;i<64;i++) t1.bit[i]=gx(in->bit[i],i>=13?in->bit[i-13]:0);
    for(unsigned i=0;i<64;i++) t2.bit[i]=gx(t1.bit[i],i+7<64?t1.bit[i+7]:0);
    for(unsigned i=0;i<64;i++) out->bit[i]=gx(t2.bit[i],i>=17?t2.bit[i-17]:0);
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
        apply(MF_SHL,&x,&x,13,&t0);
        apply(MF_XOR,&x,&t0,0,&t1);
        apply(MF_SHR,&t1,&t1,7,&t0);
        apply(MF_XOR,&t1,&t0,0,&t2);
        apply(MF_SHL,&t2,&t2,17,&t0);
        apply(MF_XOR,&t2,&t0,0,&x);
    }
    uint64_t fabric_ns=ns_now()-start;
    mf_word64 fused_in,fused_out;
    pack64(&fused_in,input);
    start=ns_now();
    for(unsigned r=0;r<rounds;r++) {
        fused_xorshift64x64(&fused_in,&fused_out);
        fused_in=fused_out;
    }
    uint64_t fused_ns=ns_now()-start;
    unpack64(&x,actual);
    uint64_t fused_values[LANES];
    unpack64(&fused_in,fused_values);
    for(unsigned i=0;i<LANES;i++) if(fused_values[i]!=actual[i]) {
        fprintf(stderr,"FUSED_DIFF_FAIL lane=%u\\n",i); return 1;
    }
    /* Independent scalar reference from the same initial lane values. */
    for(unsigned i=0;i<LANES;i++) scalar[i]=input[i];
    for(unsigned r=0;r<rounds;r++) for(unsigned i=0;i<LANES;i++) {
        uint64_t v=scalar[i]; v^=v<<13; v^=v>>7; v^=v<<17; scalar[i]=v;
    }
    for(unsigned i=0;i<LANES;i++) if(actual[i]!=scalar[i]) {
        fprintf(stderr,"LANE_DIFF_FAIL lane=%u got=%016" PRIx64 " expected=%016" PRIx64 "\n",i,actual[i],scalar[i]); return 1;
    }
    printf("MATRIXFLOW_64_LANE_INDEPENDENT_PASS lanes=%u rounds=%u hash=%016" PRIx64 "\n",LANES,rounds,hash_words(actual));
    printf("MATRIXFLOW_64_LANE_TIMING scalar_ns=%" PRIu64 " generic_bit_sliced_ns=%" PRIu64 " fused_bit_sliced_ns=%" PRIu64 " generic_ratio=%.4f fused_ratio=%.4f fusion_gain=%.4f\\n",
      scalar_ns,fabric_ns,fused_ns,(double)scalar_ns/(double)fabric_ns,
      (double)scalar_ns/(double)fused_ns,(double)fabric_ns/(double)fused_ns);
    printf("MATRIXFLOW_64_LANE_SCOPE independent_inputs=yes independent_outputs=yes os_threads=1 cpu_parallelism=not_claimed\n");
    return 0;
}
