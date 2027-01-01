#define MATRIXFLOW_FP4_LIBRARY
#include "../cache_circuits/fp4_logic_fabric.c"

/* Multi-stage pipeline: one allocation/pack, N dependent bit-sliced ALU stages,
 * one unpack/free. Scalar reference executes the same N logical stages. */

static uint64_t step_rng(uint64_t *s) {
    *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; return *s;
}
static int pipeline_case(size_t n,unsigned depth,unsigned repeats) {
    uint8_t *a=malloc(n),*b=malloc(n),*op=malloc(n);
    uint8_t *scalar=malloc(n),*scratch=malloc(n),*packed=malloc(n);
    if(!a||!b||!op||!scalar||!scratch||!packed) return 0;
    uint64_t seed=UINT64_C(0xd1b54a32d192ed03);
    for(size_t i=0;i<n;i++){
        a[i]=(uint8_t)(step_rng(&seed)&15u);
        b[i]=(uint8_t)(step_rng(&seed)&15u);
        op[i]=(uint8_t)(step_rng(&seed)&3u);
    }
    double st[15],bt[15];
    for(unsigned r=0;r<repeats;r++){
        double start=now_ns();
        memcpy(scalar,a,n);
        uint8_t *cur=scalar,*next=scratch;
        for(unsigned d=0;d<depth;d++){
            scalar_run(cur,b,op,next,n);
            uint8_t *tmp=cur;cur=next;next=tmp;
        }
        if(cur!=scalar) memcpy(scalar,cur,n);
        st[r]=now_ns()-start;

        size_t nt=(n+63u)/64u;
        tile *t=calloc(nt,sizeof(tile));
        if(!t) return 0;
        start=now_ns();
        pack(t,nt,a,b,op,n);
        for(unsigned d=0;d<depth;d++){
            bitslice_run(t,nt);
            if(d+1u<depth)
                for(size_t q=0;q<nt;q++)
                    memcpy(t[q].a,t[q].out,sizeof(t[q].a));
        }
        unpack(t,packed,n);
        bt[r]=now_ns()-start;
        free(t);
        if(memcmp(scalar,packed,n)!=0 || hash8(scalar,n)!=hash8(packed,n)){
            fprintf(stderr,"pipeline mismatch n=%zu depth=%u repeat=%u\n",n,depth,r);
            return 0;
        }
    }
    qsort(st,repeats,sizeof(double),cmpd);qsort(bt,repeats,sizeof(double),cmpd);
    double sm=st[repeats/2],bm=bt[repeats/2];
    printf("{\"type\":\"pipeline\",\"lanes\":%zu,\"depth\":%u,"
      "\"scalar_median_ns\":%.0f,\"bitsliced_pack_N_compute_unpack_median_ns\":%.0f,"
      "\"speedup\":%.6f,\"scalar_stage_lane_ops_s\":%.3f,"
      "\"bitsliced_stage_lane_ops_s\":%.3f,\"checksum\":\"%016" PRIx64 "\","
      "\"status\":\"PASS\"}\n",
      n,depth,sm,bm,sm/bm,(double)n*depth/(sm/1e9),
      (double)n*depth/(bm/1e9),hash8(scalar,n));
    free(a);free(b);free(op);free(scalar);free(scratch);free(packed);
    return 1;
}
int main(int argc,char **argv){
    (void)benchmark;
    unsigned repeats=7;
    if(argc==3&&!strcmp(argv[1],"--repeats"))repeats=(unsigned)strtoul(argv[2],0,10);
    else if(argc!=1)return 2;
    if(repeats<3||repeats>15||!(repeats&1u))return 2;
    const size_t lanes[]={65536,262144,1048576};
    const unsigned depths[]={1,2,4,8,16,32};
    puts("{\"type\":\"pipeline_header\",\"schema\":\"matrixflow-fp4-pipeline-v1\","
         "\"timed_stages\":\"pack+dependent ALU stages+unpack; reusable workspace allocation excluded for both paths\","
         "\"scalar\":\"same dependent ALU stages; working buffers allocated outside timing\","
         "\"input_generation\":\"excluded and common to both paths\"}");
    if(!check_gates()||!check_cpu())return 1;
    for(size_t i=0;i<sizeof(lanes)/sizeof(lanes[0]);i++)
        for(size_t d=0;d<sizeof(depths)/sizeof(depths[0]);d++)
            if(!pipeline_case(lanes[i],depths[d],repeats))return 1;
    return 0;
}
