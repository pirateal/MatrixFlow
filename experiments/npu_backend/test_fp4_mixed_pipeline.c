#define MATRIXFLOW_FP4_LIBRARY
#include "../cache_circuits/fp4_logic_fabric.c"

typedef struct { uint64_t b[4],op0,op1; } stage_const;

static uint64_t rng_next(uint64_t *s) {
    *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; return *s;
}
static void pack_stage_const(stage_const *dst,const uint8_t *b,const uint8_t *op,size_t n) {
    size_t nt=(n+63u)/64u;
    memset(dst,0,nt*sizeof(*dst));
    for(size_t i=0;i<n;i++){
        size_t q=i/64u;uint64_t m=UINT64_C(1)<<(i%64u);
        for(unsigned k=0;k<4;k++)if((b[i]>>k)&1u)dst[q].b[k]|=m;
        if(op[i]&1u)dst[q].op0|=m;
        if(op[i]&2u)dst[q].op1|=m;
    }
}
static void pack_initial_a(tile *t,const uint8_t *a,size_t n) {
    size_t nt=(n+63u)/64u;
    memset(t,0,nt*sizeof(*t));
    for(size_t i=0;i<n;i++){
        size_t q=i/64u;uint64_t m=UINT64_C(1)<<(i%64u);
        for(unsigned k=0;k<4;k++)if((a[i]>>k)&1u)t[q].a[k]|=m;
    }
}
static int mixed_case(size_t n,unsigned depth,unsigned repeats) {
    size_t nt=(n+63u)/64u;
    uint8_t *a=malloc(n),*scalar_cur=malloc(n),*scalar_next=malloc(n);
    uint8_t *conv_cur=malloc(n),*conv_next=malloc(n),*resident_out=malloc(n);
    uint8_t *stage_b=malloc((size_t)depth*n),*stage_op=malloc((size_t)depth*n);
    tile *work=calloc(nt,sizeof(tile));
    stage_const *constants=calloc((size_t)depth*nt,sizeof(stage_const));
    if(!a||!scalar_cur||!scalar_next||!conv_cur||!conv_next||!resident_out||
       !stage_b||!stage_op||!work||!constants)return 0;

    uint64_t seed=UINT64_C(0x94d049bb133111eb);
    for(size_t i=0;i<n;i++)a[i]=(uint8_t)(rng_next(&seed)&15u);
    for(unsigned d=0;d<depth;d++){
        uint8_t *bd=stage_b+(size_t)d*n,*od=stage_op+(size_t)d*n;
        for(size_t i=0;i<n;i++){
            bd[i]=(uint8_t)(rng_next(&seed)&15u);
            od[i]=(uint8_t)(rng_next(&seed)&3u);
        }
        pack_stage_const(constants+(size_t)d*nt,bd,od,n);
    }

    double scalar_times[15],convert_times[15],resident_times[15];
    uint64_t expected=0;
    for(unsigned r=0;r<repeats;r++){
        double start=now_ns();
        memcpy(scalar_cur,a,n);
        uint8_t *sc=scalar_cur,*sn=scalar_next;
        for(unsigned d=0;d<depth;d++){
            scalar_run(sc,stage_b+(size_t)d*n,stage_op+(size_t)d*n,sn,n);
            uint8_t *tmp=sc;sc=sn;sn=tmp;
        }
        if(sc!=scalar_cur)memcpy(scalar_cur,sc,n);
        scalar_times[r]=now_ns()-start;
        expected=hash8(scalar_cur,n);

        start=now_ns();
        uint8_t *cc=conv_cur,*cn=conv_next;
        memcpy(cc,a,n);
        for(unsigned d=0;d<depth;d++){
            pack(work,nt,cc,stage_b+(size_t)d*n,stage_op+(size_t)d*n,n);
            bitslice_run(work,nt);
            unpack(work,cn,n);
            uint8_t *tmp=cc;cc=cn;cn=tmp;
        }
        if(cc!=conv_cur)memcpy(conv_cur,cc,n);
        convert_times[r]=now_ns()-start;
        if(memcmp(scalar_cur,conv_cur,n)!=0||hash8(conv_cur,n)!=expected)return 0;

        start=now_ns();
        pack_initial_a(work,a,n);
        for(unsigned d=0;d<depth;d++){
            const stage_const *cs=constants+(size_t)d*nt;
            for(size_t q=0;q<nt;q++){
                memcpy(work[q].b,cs[q].b,sizeof(cs[q].b));
                work[q].op0=cs[q].op0;work[q].op1=cs[q].op1;
            }
            bitslice_run(work,nt);
            if(d+1u<depth)
                for(size_t q=0;q<nt;q++)
                    memcpy(work[q].a,work[q].out,sizeof(work[q].a));
        }
        unpack(work,resident_out,n);
        resident_times[r]=now_ns()-start;
        if(memcmp(scalar_cur,resident_out,n)!=0||hash8(resident_out,n)!=expected)return 0;
    }
    qsort(scalar_times,repeats,sizeof(double),cmpd);
    qsort(convert_times,repeats,sizeof(double),cmpd);
    qsort(resident_times,repeats,sizeof(double),cmpd);
    double sm=scalar_times[repeats/2],cm=convert_times[repeats/2],rm=resident_times[repeats/2];
    printf("{\"type\":\"mixed_pipeline\",\"lanes\":%zu,\"depth\":%u,"
      "\"scalar_ns\":%.0f,\"bitsliced_convert_each_stage_ns\":%.0f,"
      "\"bitsliced_resident_pack_once_ns\":%.0f,\"resident_speedup\":%.6f,"
      "\"convert_speedup\":%.6f,\"checksum\":\"%016" PRIx64 "\",\"status\":\"PASS\"}\n",
      n,depth,sm,cm,rm,sm/rm,sm/cm,expected);
    free(a);free(scalar_cur);free(scalar_next);free(conv_cur);free(conv_next);
    free(resident_out);free(stage_b);free(stage_op);free(work);free(constants);
    return 1;
}
int main(int argc,char **argv){
    (void)benchmark;
    unsigned repeats=7;
    if(argc==3&&!strcmp(argv[1],"--repeats"))repeats=(unsigned)strtoul(argv[2],0,10);
    else if(argc!=1)return 2;
    if(repeats<3||repeats>15||!(repeats&1u))return 2;
    const size_t lanes[]={65536,262144,1048576};
    const unsigned depths[]={4,8,16,32};
    puts("{\"type\":\"mixed_pipeline_header\",\"schema\":\"matrixflow-fp4-mixed-pipeline-v1\","
      "\"scalar\":\"N dependent mixed ALU stages\","
      "\"convert\":\"pack+compute+unpack at every stage\","
      "\"resident\":\"pack A once, retain intermediate bit planes, unpack once; per-stage B/op constants prepacked outside timing\","
      "\"repeats\":7}");
    if(!check_gates()||!check_cpu())return 1;
    for(size_t i=0;i<sizeof(lanes)/sizeof(lanes[0]);i++)
        for(size_t d=0;d<sizeof(depths)/sizeof(depths[0]);d++)
            if(!mixed_case(lanes[i],depths[d],repeats))return 1;
    return 0;
}
