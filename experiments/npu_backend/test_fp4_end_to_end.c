#define MATRIXFLOW_FP4_LIBRARY
#include "../cache_circuits/fp4_logic_fabric.c"

/* End-to-end benchmark: scalar reference versus allocation + pack + 64-lane
 * bit-sliced compute + unpack + free. Input generation is outside timing and
 * common to both paths. All paths validate exact output checksums. */

static uint64_t rng_step(uint64_t *s) {
    *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; return *s;
}

static int run_case(size_t n, unsigned repeats) {
    uint8_t *a=malloc(n), *b=malloc(n), *op=malloc(n);
    uint8_t *scalar=malloc(n), *packed_out=malloc(n);
    if(!a||!b||!op||!scalar||!packed_out) return 0;
    uint64_t seed=UINT64_C(0x9e3779b97f4a7c15);
    for(size_t i=0;i<n;i++) {
        a[i]=(uint8_t)(rng_step(&seed)&15u);
        b[i]=(uint8_t)(rng_step(&seed)&15u);
        op[i]=(uint8_t)(rng_step(&seed)&3u);
    }
    scalar_run(a,b,op,scalar,n);
    const uint64_t expected=hash8(scalar,n);
    double scalar_times[15], full_times[15];
    for(unsigned r=0;r<repeats;r++) {
        double s=now_ns();
        scalar_run(a,b,op,scalar,n);
        scalar_times[r]=now_ns()-s;
        s=now_ns();
        size_t nt=(n+63u)/64u;
        tile *t=calloc(nt,sizeof(tile));
        if(!t) return 0;
        pack(t,nt,a,b,op,n);
        bitslice_run(t,nt);
        unpack(t,packed_out,n);
        free(t);
        full_times[r]=now_ns()-s;
        if(hash8(packed_out,n)!=expected || memcmp(scalar,packed_out,n)!=0) {
            fprintf(stderr,"end-to-end output mismatch at n=%zu repeat=%u\n",n,r);
            return 0;
        }
    }
    qsort(scalar_times,repeats,sizeof(double),cmpd);
    qsort(full_times,repeats,sizeof(double),cmpd);
    double sm=scalar_times[repeats/2], fm=full_times[repeats/2];
    printf("{\"type\":\"e2e\",\"lanes\":%zu,\"input_bytes\":%zu,"
           "\"scalar_median_ns\":%.0f,\"bitsliced_pack_compute_unpack_alloc_median_ns\":%.0f,"
           "\"speedup\":%.6f,\"scalar_lane_ops_s\":%.3f,"
           "\"bitsliced_lane_ops_s\":%.3f,\"checksum\":\"%016" PRIx64 "\","
           "\"status\":\"PASS\"}\n",
           n,3u*n,sm,fm,sm/fm,(double)n/(sm/1e9),(double)n/(fm/1e9),expected);
    free(a);free(b);free(op);free(scalar);free(packed_out);
    return 1;
}

int main(int argc,char **argv) {
    (void)benchmark; /* This translation unit reuses helpers from the included source. */
    unsigned repeats=7;
    if(argc==3 && !strcmp(argv[1],"--repeats")) repeats=(unsigned)strtoul(argv[2],0,10);
    else if(argc!=1) return 2;
    if(repeats<3 || repeats>15 || !(repeats&1u)) return 2;
    const size_t sizes[]={1024,4096,16384,65536,262144,1048576};
    printf("{\"type\":\"e2e_header\",\"schema\":\"matrixflow-fp4-e2e-v1\","
           "\"repeats\":%u,\"timed_stages\":\"bitsliced allocation+pack+compute+unpack+free\","
           "\"input_generation\":\"excluded and common to both paths\"}\n",repeats);
    if(!check_gates() || !check_cpu()) return 1;
    for(size_t i=0;i<sizeof(sizes)/sizeof(sizes[0]);i++)
        if(!run_case(sizes[i],repeats)) return 1;
    return 0;
}
