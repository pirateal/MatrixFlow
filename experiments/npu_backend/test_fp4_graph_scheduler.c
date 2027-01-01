#define MATRIXFLOW_FP4_LIBRARY
#include "../cache_circuits/fp4_logic_fabric.c"

enum { GRAPH_NODES=7, INPUT_NODE=-1 };
typedef struct { int8_t a,b; } graph_node;
typedef struct { unsigned order[GRAPH_NODES],slot[GRAPH_NODES],last_use[GRAPH_NODES],slot_count,frontier_max; } graph_plan;
typedef struct { uint64_t b[4],op0,op1; } graph_const;

static const graph_node graph[GRAPH_NODES]={
    {INPUT_NODE,INPUT_NODE}, {INPUT_NODE,INPUT_NODE},
    {0,INPUT_NODE}, {1,INPUT_NODE}, {0,1}, {2,3}, {4,5}
};
static uint64_t sched_rng(uint64_t *s){*s^=*s<<13;*s^=*s>>7;*s^=*s<<17;return *s;}

static int build_plan(graph_plan *p){
    unsigned indegree[GRAPH_NODES]={0},done[GRAPH_NODES]={0};
    unsigned consumers[GRAPH_NODES][GRAPH_NODES]={{0}};
    memset(p,0,sizeof(*p));
    for(unsigned n=0;n<GRAPH_NODES;n++){
        int src[2]={graph[n].a,graph[n].b};
        for(unsigned k=0;k<2;k++)if(src[k]>=0){
            if((unsigned)src[k]>=GRAPH_NODES|| (unsigned)src[k]>=n)return 0;
            indegree[n]++;consumers[(unsigned)src[k]][n]=1;
            p->last_use[(unsigned)src[k]]=n;
        }
    }
    for(unsigned pos=0;pos<GRAPH_NODES;pos++){
        int pick=-1;unsigned best_live_inputs=0,has_ready_root=0;
        for(unsigned n=0;n<GRAPH_NODES;n++)
            if(!done[n]&&indegree[n]==0&&graph[n].a==INPUT_NODE&&graph[n].b==INPUT_NODE)has_ready_root=1;
        /* Materialize independent roots first; then prefer ready joins with
         * more live parents, which shortens the lifetime of branch values. */
        for(unsigned n=0;n<GRAPH_NODES;n++)if(!done[n]&&indegree[n]==0){
            unsigned parents=(graph[n].a>=0)+(graph[n].b>=0);
            if(has_ready_root&&parents!=0)continue;
            if(pick<0||parents>best_live_inputs){pick=(int)n;best_live_inputs=parents;}
        }
        if(pick<0)return 0;
        unsigned n=(unsigned)pick;done[n]=1;p->order[pos]=n;
        for(unsigned c=0;c<GRAPH_NODES;c++)if(consumers[n][c])indegree[c]--;
    }
    /* Compute live intervals in scheduled positions, not node-ID order. */
    unsigned pos_of[GRAPH_NODES];
    for(unsigned pos=0;pos<GRAPH_NODES;pos++)pos_of[p->order[pos]]=pos;
    for(unsigned n=0;n<GRAPH_NODES;n++){
        unsigned last=pos_of[n];
        for(unsigned c=0;c<GRAPH_NODES;c++)
            if(consumers[n][c]&&pos_of[c]>last)last=pos_of[c];
        p->last_use[n]=last;
    }
    unsigned free_slots[GRAPH_NODES],free_count=0;
    for(unsigned pos=0;pos<GRAPH_NODES;pos++){
        unsigned n=p->order[pos],slot=GRAPH_NODES;
        int srcs[2]={graph[n].a,graph[n].b};
        /* If a source dies at this node, its output plane can become the
         * destination after both operands have been copied into tile inputs. */
        for(unsigned k=0;k<2;k++)if(srcs[k]>=0&&p->last_use[(unsigned)srcs[k]]==pos){
            slot=p->slot[(unsigned)srcs[k]];break;
        }
        if(slot==GRAPH_NODES){
            if(free_count)slot=free_slots[--free_count];
            else slot=p->slot_count++;
        }
        p->slot[n]=slot;
        for(unsigned k=0;k<2;k++){
            int src=srcs[k];
            if(src>=0&&p->last_use[(unsigned)src]==pos&&p->slot[(unsigned)src]!=slot){
                if(free_count>=GRAPH_NODES)return 0;
                free_slots[free_count++]=p->slot[(unsigned)src];
            }
        }
    }
    /* Maximum simultaneously-ready frontier, using a fresh dependency count. */
    unsigned indegree2[GRAPH_NODES]={0},done2[GRAPH_NODES]={0};
    for(unsigned n=0;n<GRAPH_NODES;n++)for(unsigned k=0;k<2;k++){
        int src=k?graph[n].b:graph[n].a;if(src>=0)indegree2[n]++;
    }
    for(unsigned pos=0;pos<GRAPH_NODES;pos++){
        unsigned ready=0;
        for(unsigned n=0;n<GRAPH_NODES;n++)if(!done2[n]&&indegree2[n]==0)ready++;
        if(ready>p->frontier_max)p->frontier_max=ready;
        unsigned n=p->order[pos];done2[n]=1;
        for(unsigned c=0;c<GRAPH_NODES;c++)if(consumers[n][c])indegree2[c]--;
    }
    return p->slot_count>0&&p->slot_count<=GRAPH_NODES;
}

static void pack_graph_constants(graph_const *pc,const uint8_t *bs,const uint8_t *ops,size_t n){
    size_t nt=(n+63u)/64u;memset(pc,0,(size_t)GRAPH_NODES*nt*sizeof(*pc));
    for(unsigned d=0;d<GRAPH_NODES;d++)for(size_t i=0;i<n;i++){
        graph_const *c=&pc[(size_t)d*nt+i/64u];uint64_t m=UINT64_C(1)<<(i%64u);
        if(graph[d].b==INPUT_NODE)for(unsigned k=0;k<4;k++)
            if((bs[(size_t)d*n+i]>>k)&1u)c->b[k]|=m;
        if(ops[(size_t)d*n+i]&1u)c->op0|=m;
        if(ops[(size_t)d*n+i]&2u)c->op1|=m;
    }
}
static void pack_graph_input(uint64_t (*planes)[4],const uint8_t *a,size_t n){
    size_t nt=(n+63u)/64u;memset(planes,0,nt*sizeof(*planes));
    for(size_t i=0;i<n;i++)for(unsigned k=0;k<4;k++)
        if((a[i]>>k)&1u)planes[i/64u][k]|=UINT64_C(1)<<(i%64u);
}
static void unpack_graph(const tile *t,uint8_t *out,size_t n){
    for(size_t i=0;i<n;i++){uint8_t v=0;size_t q=i/64u;unsigned l=(unsigned)(i%64u);
        for(unsigned k=0;k<4;k++)v|=(uint8_t)(((t[q].out[k]>>l)&1u)<<k);
        out[i]=v;
    }
}
static void scalar_graph(const uint8_t *input,const uint8_t *bs,const uint8_t *ops,
                         uint8_t *out[GRAPH_NODES],size_t n,const graph_plan *p){
    for(unsigned pos=0;pos<GRAPH_NODES;pos++){
        unsigned d=p->order[pos];
        for(size_t i=0;i<n;i++){
            int a=graph[d].a,b=graph[d].b;
            uint8_t av=a==INPUT_NODE?input[i]:out[(unsigned)a][i];
            uint8_t bv=b==INPUT_NODE?bs[(size_t)d*n+i]:out[(unsigned)b][i];
            out[d][i]=refalu(av,bv,ops[(size_t)d*n+i]);
        }
    }
}
static void resident_graph(const uint8_t *input,const graph_const *pc,
                           uint64_t (*inplanes)[4],tile *slots,size_t nt,size_t n,
                           uint8_t *output,const graph_plan *p,
                           uint8_t *expected[GRAPH_NODES],uint8_t *scratch){
    pack_graph_input(inplanes,input,n);
    for(unsigned pos=0;pos<GRAPH_NODES;pos++){
        unsigned d=p->order[pos],dst=p->slot[d];
        for(size_t q=0;q<nt;q++){
            tile *t=&slots[(size_t)dst*nt+q];
            graph_const *c=(graph_const*)&pc[(size_t)d*nt+q];
            if(graph[d].a==INPUT_NODE)memcpy(t->a,inplanes[q],sizeof(t->a));
            else memcpy(t->a,slots[(size_t)p->slot[(unsigned)graph[d].a]*nt+q].out,sizeof(t->a));
            if(graph[d].b==INPUT_NODE)memcpy(t->b,c->b,sizeof(t->b));
            else memcpy(t->b,slots[(size_t)p->slot[(unsigned)graph[d].b]*nt+q].out,sizeof(t->b));
            t->op0=c->op0;t->op1=c->op1;
        }
        bitslice_run(&slots[(size_t)dst*nt],nt);
        if(expected){
            unpack_graph(&slots[(size_t)dst*nt],scratch,n);
            if(memcmp(scratch,expected[d],n)){
                fprintf(stderr,"scheduled node mismatch node=%u lanes=%zu\\n",d,n);exit(1);
            }
        }
    }
    unpack_graph(&slots[(size_t)p->slot[GRAPH_NODES-1]*nt],output,n);
}
static int scheduler_case(size_t n,unsigned reps,const graph_plan *p){
    size_t nt=(n+63u)/64u,bytes=(size_t)GRAPH_NODES*n;
    uint8_t *input=malloc(n),*bs=malloc(bytes),*ops=malloc(bytes),*out=malloc(n),*scratch=malloc(n);
    uint8_t *scalar[GRAPH_NODES];for(unsigned d=0;d<GRAPH_NODES;d++)scalar[d]=malloc(n);
    graph_const *pc=calloc((size_t)GRAPH_NODES*nt,sizeof(*pc));
    tile *slots=calloc((size_t)p->slot_count*nt,sizeof(tile));
    uint64_t (*inplanes)[4]=calloc(nt,sizeof(*inplanes));
    if(!input||!bs||!ops||!out||!scratch||!pc||!slots||!inplanes)return 0;
    for(unsigned d=0;d<GRAPH_NODES;d++)if(!scalar[d])return 0;
    uint64_t seed=UINT64_C(0x9e3779b97f4a7c15);
    for(size_t i=0;i<n;i++)input[i]=(uint8_t)(sched_rng(&seed)&15u);
    for(unsigned d=0;d<GRAPH_NODES;d++)for(size_t i=0;i<n;i++){
        bs[(size_t)d*n+i]=(uint8_t)(sched_rng(&seed)&15u);
        ops[(size_t)d*n+i]=(uint8_t)(sched_rng(&seed)&3u);
    }
    double prep0=now_ns();pack_graph_constants(pc,bs,ops,n);double prep=now_ns()-prep0;
    double st[15],rt[15];uint64_t checksum=0;
    for(unsigned r=0;r<reps;r++){
        double t=now_ns();scalar_graph(input,bs,ops,scalar,n,p);st[r]=now_ns()-t;
        t=now_ns();resident_graph(input,pc,inplanes,slots,nt,n,out,p,NULL,scratch);rt[r]=now_ns()-t;
        resident_graph(input,pc,inplanes,slots,nt,n,out,p,scalar,scratch);
        checksum=hash8(scalar[GRAPH_NODES-1],n);
        if(memcmp(out,scalar[GRAPH_NODES-1],n)||hash8(out,n)!=checksum)return 0;
    }
    qsort(st,reps,sizeof(double),cmpd);qsort(rt,reps,sizeof(double),cmpd);
    double sm=st[reps/2],rm=rt[reps/2];
    size_t bytes_naive=(size_t)GRAPH_NODES*nt*sizeof(tile);
    size_t bytes_reuse=(size_t)p->slot_count*nt*sizeof(tile);
    printf("{\"type\":\"scheduler\",\"lanes\":%zu,\"nodes\":%u,\"slots\":%u,"
      "\"naive_bytes\":%zu,\"reused_bytes\":%zu,\"working_set_reduction\":%.6f,"
      "\"prep_ns\":%.0f,\"scalar_ns\":%.0f,\"resident_ns\":%.0f,"
      "\"resident_speedup\":%.6f,\"checksum\":\"%016" PRIx64 "\",\"status\":\"PASS\"}\n",
      n,GRAPH_NODES,p->slot_count,bytes_naive,bytes_reuse,
      1.0-(double)bytes_reuse/(double)bytes_naive,prep,sm,rm,sm/rm,checksum);
    const unsigned counts[]={1,2,4,8,16,32,64};
    for(size_t k=0;k<sizeof(counts)/sizeof(counts[0]);k++){
        double a=sm*counts[k],b=prep+rm*counts[k];
        printf("{\"type\":\"scheduler_amortization\",\"lanes\":%zu,\"invocations\":%u,\"speedup\":%.6f}\n",
          n,counts[k],a/b);
    }
    for(unsigned d=0;d<GRAPH_NODES;d++)free(scalar[d]);
    free(input);free(bs);free(ops);free(out);free(scratch);free(pc);free(slots);free(inplanes);
    return 1;
}
int main(int argc,char **argv){
    unsigned reps=7;(void)benchmark;
    if(argc==3&&!strcmp(argv[1],"--repeats"))reps=(unsigned)strtoul(argv[2],0,10);
    else if(argc!=1)return 2;
    if(reps<3||reps>15||!(reps&1u))return 2;
    graph_plan plan;
    if(!build_plan(&plan)||!check_gates()||!check_cpu())return 1;
    printf("{\"type\":\"schedule_plan\",\"nodes\":%u,\"storage_slots\":%u,"
      "\"naive_slots\":%u,\"max_ready_frontier\":%u,\"order\":[",
      GRAPH_NODES,plan.slot_count,GRAPH_NODES,plan.frontier_max);
    for(unsigned i=0;i<GRAPH_NODES;i++)printf("%s%u",i?",":"",plan.order[i]);
    puts("]}");
    const size_t sizes[]={65536,262144,1048576};
    for(size_t i=0;i<sizeof(sizes)/sizeof(sizes[0]);i++)
        if(!scheduler_case(sizes[i],reps,&plan))return 1;
    return 0;
}
