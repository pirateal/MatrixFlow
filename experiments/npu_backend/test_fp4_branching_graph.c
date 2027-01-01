#define MATRIXFLOW_FP4_LIBRARY
#include "../cache_circuits/fp4_logic_fabric.c"

enum { NODES=7 };
static const int8_t SRC_A[NODES]={-1,-1,0,1,0,2,4};
static const int8_t SRC_B[NODES]={-1,-1,-1,-1,1,3,5};
typedef struct { uint64_t b[4],op0,op1; } packed_const;

static uint64_t graph_rng(uint64_t *s){
    *s^=*s<<13;*s^=*s>>7;*s^=*s<<17;return *s;
}
static void graph_pack_const(packed_const *p,const uint8_t *b,const uint8_t *op,size_t n){
    size_t nt=(n+63u)/64u;memset(p,0,NODES*nt*sizeof(*p));
    for(unsigned d=0;d<NODES;d++)for(size_t i=0;i<n;i++){
        size_t q=(size_t)d*nt+i/64u;uint64_t m=UINT64_C(1)<<(i%64u);
        if(d<4)for(unsigned k=0;k<4;k++)if((b[(size_t)d*n+i]>>k)&1u)p[q].b[k]|=m;
        if(op[(size_t)d*n+i]&1u)p[q].op0|=m;
        if(op[(size_t)d*n+i]&2u)p[q].op1|=m;
    }
}
static void graph_pack_input(uint64_t (*planes)[4],const uint8_t *a,size_t n){
    size_t nt=(n+63u)/64u;memset(planes,0,nt*sizeof(*planes));
    for(size_t i=0;i<n;i++)for(unsigned k=0;k<4;k++)
        if((a[i]>>k)&1u)planes[i/64u][k]|=UINT64_C(1)<<(i%64u);
}
static void graph_unpack_node(const tile *t,uint8_t *out,size_t n){
    for(size_t i=0;i<n;i++){uint8_t v=0;size_t q=i/64u;unsigned l=(unsigned)(i%64u);
        for(unsigned k=0;k<4;k++) { v|=(uint8_t)(((t[q].out[k]>>l)&1u)<<k); }
        out[i]=v;
    }
}
static void graph_scalar(const uint8_t *input,const uint8_t *bs,const uint8_t *ops,
                         uint8_t *out[NODES],size_t n){
    for(unsigned d=0;d<NODES;d++)for(size_t i=0;i<n;i++){
        uint8_t av=SRC_A[d]<0?input[i]:out[(unsigned)SRC_A[d]][i];
        uint8_t bv=SRC_B[d]<0?bs[(size_t)d*n+i]:out[(unsigned)SRC_B[d]][i];
        out[d][i]=refalu(av,bv,ops[(size_t)d*n+i]);
    }
}
static void graph_resident(const uint8_t *input,const packed_const *pc,
                           uint64_t (*inplanes)[4],tile *nodes,size_t nt,size_t n,
                           uint8_t *output){
    graph_pack_input(inplanes,input,n);
    for(unsigned d=0;d<NODES;d++){
        for(size_t q=0;q<nt;q++){
            tile *t=&nodes[(size_t)d*nt+q];
            const packed_const *c=&pc[(size_t)d*nt+q];
            if(SRC_A[d]<0)memcpy(t->a,inplanes[q],sizeof(t->a));
            else memcpy(t->a,nodes[((size_t)SRC_A[d])*nt+q].out,sizeof(t->a));
            if(SRC_B[d]<0)memcpy(t->b,c->b,sizeof(t->b));
            else memcpy(t->b,nodes[((size_t)SRC_B[d])*nt+q].out,sizeof(t->b));
            t->op0=c->op0;t->op1=c->op1;
        }
        bitslice_run(&nodes[(size_t)d*nt],nt);
    }
    graph_unpack_node(&nodes[(NODES-1u)*nt],output,n);
}
static int graph_validate_resident(const tile *nodes,size_t nt,size_t n,
                                   uint8_t *scratch,uint8_t *expected[NODES]){
    for(unsigned d=0;d<NODES;d++){
        graph_unpack_node(&nodes[(size_t)d*nt],scratch,n);
        if(memcmp(scratch,expected[d],n))return 0;
    }
    return 1;
}
static void graph_convert(const uint8_t *input,const uint8_t *bs,const uint8_t *ops,
                          uint8_t *out[NODES],tile *tmp,uint8_t *aa,uint8_t *bb,
                          size_t nt,size_t n){
    for(unsigned d=0;d<NODES;d++){
        for(size_t i=0;i<n;i++){
            aa[i]=SRC_A[d]<0?input[i]:out[(unsigned)SRC_A[d]][i];
            bb[i]=SRC_B[d]<0?bs[(size_t)d*n+i]:out[(unsigned)SRC_B[d]][i];
        }
        pack(tmp,nt,aa,bb,ops+(size_t)d*n,n);bitslice_run(tmp,nt);
        graph_unpack_node(tmp,out[d],n);
    }
}
static int graph_case(size_t n,unsigned repeats){
    size_t nt=(n+63u)/64u, graph_bytes=(size_t)NODES*n;
    uint8_t *input=malloc(n),*bs=malloc(graph_bytes),*ops=malloc(graph_bytes);
    uint8_t *scalar[NODES],*converted[NODES],*resident=malloc(n);
    uint8_t *conv_a=malloc(n),*conv_b=malloc(n);
    for(unsigned d=0;d<NODES;d++){scalar[d]=malloc(n);converted[d]=malloc(n);}
    tile *nodes=calloc((size_t)NODES*nt,sizeof(tile)),*tmp=calloc(nt,sizeof(tile));
    uint64_t (*inplanes)[4]=calloc(nt,sizeof(*inplanes));
    packed_const *pc=calloc((size_t)NODES*nt,sizeof(*pc));
    if(!input||!bs||!ops||!resident||!conv_a||!conv_b||!nodes||!tmp||!inplanes||!pc)return 0;
    for(unsigned d=0;d<NODES;d++)if(!scalar[d]||!converted[d])return 0;
    uint64_t seed=UINT64_C(0x243f6a8885a308d3);
    for(size_t i=0;i<n;i++)input[i]=(uint8_t)(graph_rng(&seed)&15u);
    for(unsigned d=0;d<NODES;d++)for(size_t i=0;i<n;i++){
        bs[(size_t)d*n+i]=(uint8_t)(graph_rng(&seed)&15u);
        ops[(size_t)d*n+i]=(uint8_t)(graph_rng(&seed)&3u);
    }
    double prep0=now_ns();graph_pack_const(pc,bs,ops,n);double prep_ns=now_ns()-prep0;
    double st[15],ct[15],rt[15];uint64_t checksum=0;
    for(unsigned r=0;r<repeats;r++){
        double t0=now_ns();graph_scalar(input,bs,ops,scalar,n);st[r]=now_ns()-t0;
        t0=now_ns();graph_convert(input,bs,ops,converted,tmp,conv_a,conv_b,nt,n);ct[r]=now_ns()-t0;
        t0=now_ns();graph_resident(input,pc,inplanes,nodes,nt,n,resident);rt[r]=now_ns()-t0;
        if(!graph_validate_resident(nodes,nt,n,conv_a,scalar)){
            fprintf(stderr,"resident intermediate mismatch lanes=%zu repeat=%u\n",n,r);return 0;
        }
        checksum=hash8(scalar[NODES-1],n);
        int mismatch=memcmp(scalar[NODES-1],resident,n)!=0;
        for(unsigned d=0;d<NODES;d++)if(memcmp(scalar[d],converted[d],n))mismatch=1;
        if(mismatch||hash8(resident,n)!=checksum){
            fprintf(stderr,"graph mismatch lanes=%zu repeat=%u\n",n,r);return 0;
        }
    }
    qsort(st,repeats,sizeof(double),cmpd);qsort(ct,repeats,sizeof(double),cmpd);
    qsort(rt,repeats,sizeof(double),cmpd);
    double sm=st[repeats/2],cm=ct[repeats/2],rm=rt[repeats/2];
    printf("{\"type\":\"graph\",\"lanes\":%zu,\"nodes\":%u,\"prep_ns\":%.0f,"
      "\"scalar_ns\":%.0f,\"convert_each_node_ns\":%.0f,\"resident_invoke_ns\":%.0f,"
      "\"resident_speedup\":%.6f,\"convert_speedup\":%.6f,\"checksum\":\"%016" PRIx64 "\",\"status\":\"PASS\"}\n",
      n,NODES,prep_ns,sm,cm,rm,sm/rm,sm/cm,checksum);
    const unsigned invocations[]={1,2,4,8,16,32,64};
    for(size_t k=0;k<sizeof(invocations)/sizeof(invocations[0]);k++){
        unsigned count=invocations[k];
        double total_scalar=sm*count,total_resident=prep_ns+rm*count;
        printf("{\"type\":\"amortization\",\"lanes\":%zu,\"invocations\":%u,"
          "\"scalar_total_ns\":%.0f,\"resident_prep_plus_total_ns\":%.0f,"
          "\"speedup\":%.6f}\n",n,count,total_scalar,total_resident,total_scalar/total_resident);
    }
    for(unsigned d=0;d<NODES;d++){free(scalar[d]);free(converted[d]);}
    free(input);free(bs);free(ops);free(resident);free(conv_a);free(conv_b);free(nodes);free(tmp);free(inplanes);free(pc);
    return 1;
}
int main(int argc,char **argv){
    (void)benchmark;unsigned repeats=7;
    if(argc==3&&!strcmp(argv[1],"--repeats"))repeats=(unsigned)strtoul(argv[2],0,10);
    else if(argc!=1)return 2;
    if(repeats<3||repeats>15||!(repeats&1u))return 2;
    const size_t sizes[]={65536,262144,1048576};
    puts("{\"type\":\"graph_header\",\"schema\":\"matrixflow-fp4-branching-graph-v1\","
      "\"graph\":\"A->N0,N1; N0->N2,N4; N1->N3,N4; N2,N3->N5; N4,N5->N6\","
      "\"preparation\":\"prepack all stage constants once; report separately\","
      "\"resident\":\"one input pack, branch/fanout/merge in bitplanes, one final unpack\"}");
    if(!check_gates()||!check_cpu())return 1;
    for(size_t i=0;i<sizeof(sizes)/sizeof(sizes[0]);i++)if(!graph_case(sizes[i],repeats))return 1;
    return 0;
}
