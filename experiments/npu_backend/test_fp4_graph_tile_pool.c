#define MATRIXFLOW_FP4_LIBRARY
#include "../cache_circuits/fp4_logic_fabric.c"
#include <pthread.h>

#ifndef MF_WORKERS
#define MF_WORKERS 3
#endif
#ifndef MF_TILE_CHUNK
#define MF_TILE_CHUNK 256
#endif
#if MF_WORKERS < 1 || MF_WORKERS > 4
#error "MF_WORKERS must be between 1 and 4"
#endif
#if MF_TILE_CHUNK < 1
#error "MF_TILE_CHUNK must be positive"
#endif
enum { TN=7, TIN=-1, WORKERS=MF_WORKERS };
typedef struct { int8_t a,b; } tnode;
typedef struct { uint64_t b[4],op0,op1; } tconst;
typedef struct {
    unsigned node,begin,end,nt,dst,chunk,stride;
    int a_slot,b_slot,a_input,b_input;
    const uint64_t (*input)[4]; const tconst *constants; tile *slots;
} tile_task;
typedef struct tile_pool tile_pool;
typedef struct { tile_pool *pool; unsigned id; } tile_arg;
struct tile_pool {
    pthread_mutex_t mutex; pthread_cond_t work_cv,done_cv;
    pthread_t threads[WORKERS]; tile_arg args[WORKERS]; unsigned created;
    unsigned generation,pending,task_count; int stop;
    tile_task tasks[WORKERS];
};
static const tnode graph[TN]={{TIN,TIN},{TIN,TIN},{0,TIN},{1,TIN},{0,1},{2,3},{4,5}};
static const unsigned order[TN]={0,1,4,2,3,5,6};
static const unsigned slots[TN]={0,1,0,1,2,0,2};

static uint64_t rng64(uint64_t *s){*s^=*s<<13;*s^=*s>>7;*s^=*s<<17;return *s;}
static void pack_input(uint64_t (*p)[4],const uint8_t *a,size_t n){
    size_t nt=(n+63u)/64u;memset(p,0,nt*sizeof(*p));
    for(size_t i=0;i<n;i++)for(unsigned k=0;k<4;k++)if((a[i]>>k)&1u)p[i/64u][k]|=UINT64_C(1)<<(i%64u);
}
static void pack_const(tconst *p,const uint8_t *b,const uint8_t *op,size_t n){
    size_t nt=(n+63u)/64u;memset(p,0,(size_t)TN*nt*sizeof(*p));
    for(unsigned d=0;d<TN;d++)for(size_t i=0;i<n;i++){
        tconst *c=&p[(size_t)d*nt+i/64u];uint64_t m=UINT64_C(1)<<(i%64u);
        if(graph[d].b==TIN)for(unsigned k=0;k<4;k++)if((b[(size_t)d*n+i]>>k)&1u)c->b[k]|=m;
        if(op[(size_t)d*n+i]&1u) { c->op0|=m; }
        if(op[(size_t)d*n+i]&2u) { c->op1|=m; }
    }
}
static void unpack_tiles(const tile *t,uint8_t *o,size_t n){
    for(size_t i=0;i<n;i++){uint8_t v=0;size_t q=i/64u;unsigned lane=(unsigned)(i%64u);
        for(unsigned k=0;k<4;k++) { v|=(uint8_t)(((t[q].out[k]>>lane)&1u)<<k); }
        o[i]=v;
    }
}
static void scalar_ref(const uint8_t *input,const uint8_t *b,const uint8_t *op,
                       uint8_t *out[TN],size_t n){
    for(unsigned p=0;p<TN;p++){unsigned d=order[p];for(size_t i=0;i<n;i++){
        uint8_t a=graph[d].a==TIN?input[i]:out[(unsigned)graph[d].a][i];
        uint8_t z=graph[d].b==TIN?b[(size_t)d*n+i]:out[(unsigned)graph[d].b][i];
        out[d][i]=refalu(a,z,op[(size_t)d*n+i]);
    }}
}
static void run_compact_seq(const uint8_t *input,const tconst *pc,uint64_t (*ip)[4],
                            tile *buf,size_t nt,size_t n,uint8_t *out){
    pack_input(ip,input,n);
    for(unsigned p=0;p<TN;p++){unsigned d=order[p],dst=slots[d];for(size_t q=0;q<nt;q++){
        tile *t=&buf[(size_t)dst*nt+q];const tconst *c=&pc[(size_t)d*nt+q];
        if(graph[d].a==TIN)memcpy(t->a,ip[q],sizeof(t->a));
        else memcpy(t->a,buf[(size_t)slots[(unsigned)graph[d].a]*nt+q].out,sizeof(t->a));
        if(graph[d].b==TIN)memcpy(t->b,c->b,sizeof(t->b));
        else memcpy(t->b,buf[(size_t)slots[(unsigned)graph[d].b]*nt+q].out,sizeof(t->b));
        t->op0=c->op0;t->op1=c->op1;
    }bitslice_run(&buf[(size_t)dst*nt],nt);}
    unpack_tiles(&buf[(size_t)slots[6]*nt],out,n);
}
static void tile_worker_body(const tile_task *x){
    unsigned d=x->node;
    for(unsigned base=x->begin;base<x->end;base+=x->stride){
        unsigned limit=base+x->chunk;
        if(limit>x->end)limit=x->end;
        for(unsigned q=base;q<limit;q++){
            tile *t=&x->slots[(size_t)x->dst*x->nt+q];const tconst *c=&x->constants[(size_t)d*x->nt+q];
            if(x->a_input)memcpy(t->a,x->input[q],sizeof(t->a));
            else memcpy(t->a,x->slots[(size_t)x->a_slot*x->nt+q].out,sizeof(t->a));
            if(x->b_input)memcpy(t->b,c->b,sizeof(t->b));
            else memcpy(t->b,x->slots[(size_t)x->b_slot*x->nt+q].out,sizeof(t->b));
            t->op0=c->op0;t->op1=c->op1;
            alu_bs(t->a,t->b,t->op0,t->op1,t->out);
        }
    }
}
static void *tile_worker(void *arg){
    tile_arg *a=(tile_arg*)arg;tile_pool *p=a->pool;unsigned seen=0;
    pthread_mutex_lock(&p->mutex);
    for(;;){
        while(p->generation==seen&&!p->stop)pthread_cond_wait(&p->work_cv,&p->mutex);
        if(p->stop) { break; }
        seen=p->generation;
        if(a->id<p->task_count){
            tile_task task=p->tasks[a->id];pthread_mutex_unlock(&p->mutex);
            tile_worker_body(&task);pthread_mutex_lock(&p->mutex);
            if(--p->pending==0)pthread_cond_signal(&p->done_cv);
        }
    }
    pthread_mutex_unlock(&p->mutex);return NULL;
}
static int pool_init(tile_pool *p){
    memset(p,0,sizeof(*p));
    if(pthread_mutex_init(&p->mutex,NULL))return 0;
    if(pthread_cond_init(&p->work_cv,NULL)){pthread_mutex_destroy(&p->mutex);return 0;}
    if(pthread_cond_init(&p->done_cv,NULL)){pthread_cond_destroy(&p->work_cv);pthread_mutex_destroy(&p->mutex);return 0;}
    for(unsigned i=0;i<WORKERS;i++){
        p->args[i]=(tile_arg){p,i};
        if(pthread_create(&p->threads[i],NULL,tile_worker,&p->args[i])!=0){
            pthread_mutex_lock(&p->mutex);p->stop=1;pthread_cond_broadcast(&p->work_cv);pthread_mutex_unlock(&p->mutex);
            for(unsigned j=0;j<p->created;j++)pthread_join(p->threads[j],NULL);
            pthread_cond_destroy(&p->done_cv);pthread_cond_destroy(&p->work_cv);pthread_mutex_destroy(&p->mutex);return 0;
        }p->created++;
    }return 1;
}
static int pool_dispatch(tile_pool *p,const tile_task tasks[WORKERS]){
    pthread_mutex_lock(&p->mutex);
    for(unsigned i=0;i<WORKERS;i++)p->tasks[i]=tasks[i];
    p->task_count=WORKERS;p->pending=WORKERS;p->generation++;
    pthread_cond_broadcast(&p->work_cv);
    while(p->pending)pthread_cond_wait(&p->done_cv,&p->mutex);
    pthread_mutex_unlock(&p->mutex);return 1;
}
static void pool_destroy(tile_pool *p){
    pthread_mutex_lock(&p->mutex);p->stop=1;pthread_cond_broadcast(&p->work_cv);pthread_mutex_unlock(&p->mutex);
    for(unsigned i=0;i<p->created;i++)pthread_join(p->threads[i],NULL);
    pthread_cond_destroy(&p->done_cv);pthread_cond_destroy(&p->work_cv);pthread_mutex_destroy(&p->mutex);
}
static int run_compact_tiles(const uint8_t *input,const tconst *pc,uint64_t (*ip)[4],
                             tile *buf,size_t nt,size_t n,uint8_t *out,tile_pool *pool,
                             uint8_t *expected[TN],uint8_t *scratch){
    pack_input(ip,input,n);
    for(unsigned p=0;p<TN;p++){
        unsigned d=order[p],dst=slots[d];
        if(nt<8192){
            for(size_t q=0;q<nt;q++){
                tile *t=&buf[(size_t)dst*nt+q];const tconst *c=&pc[(size_t)d*nt+q];
                if(graph[d].a==TIN)memcpy(t->a,ip[q],sizeof(t->a));
                else memcpy(t->a,buf[(size_t)slots[(unsigned)graph[d].a]*nt+q].out,sizeof(t->a));
                if(graph[d].b==TIN)memcpy(t->b,c->b,sizeof(t->b));
                else memcpy(t->b,buf[(size_t)slots[(unsigned)graph[d].b]*nt+q].out,sizeof(t->b));
                t->op0=c->op0;t->op1=c->op1;alu_bs(t->a,t->b,t->op0,t->op1,t->out);
            }
        }else{
            tile_task tasks[WORKERS];unsigned srca=graph[d].a==TIN?0:slots[(unsigned)graph[d].a];
            unsigned srcb=graph[d].b==TIN?0:slots[(unsigned)graph[d].b];
            for(unsigned w=0;w<WORKERS;w++){
                unsigned chunk=MF_TILE_CHUNK;
                tasks[w]=(tile_task){d,w*chunk,(unsigned)nt,(unsigned)nt,dst,
                    chunk,chunk*WORKERS,srca,srcb,graph[d].a==TIN,graph[d].b==TIN,
                    (const uint64_t (*)[4])ip,pc,buf};
            }
            if(!pool_dispatch(pool,tasks))return 0;
        }
        if(expected){unpack_tiles(&buf[(size_t)dst*nt],scratch,n);
            if(memcmp(scratch,expected[d],n)){fprintf(stderr,"tile-pool node mismatch %u lanes=%zu\n",d,n);return 0;}}
    }
    unpack_tiles(&buf[(size_t)slots[6]*nt],out,n);return 1;
}
static int run_case(size_t n,unsigned reps){
    size_t nt=(n+63u)/64u,bytes=(size_t)TN*n;
    uint8_t *input=malloc(n),*b=malloc(bytes),*op=malloc(bytes),*out=malloc(n),*scratch=malloc(n);
    uint8_t *scalar[TN];for(unsigned d=0;d<TN;d++)scalar[d]=malloc(n);
    tconst *pc=calloc((size_t)TN*nt,sizeof(*pc));
    tile *seq=calloc((size_t)3*nt,sizeof(tile)),*par=calloc((size_t)3*nt,sizeof(tile));
    uint64_t (*ip)[4]=calloc(nt,sizeof(*ip));
    if(!input||!b||!op||!out||!scratch||!pc||!seq||!par||!ip)return 0;
    for(unsigned d=0;d<TN;d++)if(!scalar[d])return 0;
    uint64_t seed=UINT64_C(0xbb67ae8584caa73b);
    for(size_t i=0;i<n;i++)input[i]=(uint8_t)(rng64(&seed)&15u);
    for(unsigned d=0;d<TN;d++)for(size_t i=0;i<n;i++){b[(size_t)d*n+i]=(uint8_t)(rng64(&seed)&15u);op[(size_t)d*n+i]=(uint8_t)(rng64(&seed)&3u);}
    double t=now_ns();pack_const((tconst*)pc,b,op,n);double prep=now_ns()-t;
    tile_pool pool;double init0=now_ns();if(!pool_init(&pool))return 0;double init_ns=now_ns()-init0;
    double st[15],sq[15],pq[15];uint64_t sum=0;
    for(unsigned r=0;r<reps;r++){
        t=now_ns();scalar_ref(input,b,op,scalar,n);st[r]=now_ns()-t;
        t=now_ns();run_compact_seq(input,pc,ip,seq,nt,n,out);sq[r]=now_ns()-t;
        if(memcmp(out,scalar[6],n))return 0;
        t=now_ns();if(!run_compact_tiles(input,pc,ip,par,nt,n,out,&pool,NULL,scratch))return 0;pq[r]=now_ns()-t;
        if(memcmp(out,scalar[6],n))return 0;
        if(!run_compact_tiles(input,pc,ip,par,nt,n,out,&pool,scalar,scratch))return 0;
        sum=hash8(out,n);
    }
    pool_destroy(&pool);
    qsort(st,reps,sizeof(double),cmpd);qsort(sq,reps,sizeof(double),cmpd);qsort(pq,reps,sizeof(double),cmpd);
    double sm=st[reps/2],qm=sq[reps/2],pm=pq[reps/2];
    printf("{\"type\":\"tile_pool\",\"workers\":%d,\"tile_chunk\":%d,\"lanes\":%zu,\"tiles\":%zu,\"prep_ns\":%.0f,"
      "\"pool_init_ns\":%.0f,\"scalar_ns\":%.0f,\"compact_seq_3slot_ns\":%.0f,"
      "\"compact_tile_pool_3slot_ns\":%.0f,\"tile_pool_speedup\":%.6f,"
      "\"compact_bytes\":%zu,\"parallel_bytes\":%zu,\"checksum\":\"%016" PRIx64 "\",\"status\":\"PASS\"}\n",
      WORKERS,MF_TILE_CHUNK,n,nt,prep,init_ns,sm,qm,pm,qm/pm,(size_t)3*nt*sizeof(tile),(size_t)3*nt*sizeof(tile),sum);
    for(unsigned d=0;d<TN;d++)free(scalar[d]);
    free(input);free(b);free(op);free(out);free(scratch);free((void*)pc);free(seq);free(par);free(ip);return 1;
}
int main(int argc,char **argv){
    unsigned reps=7;(void)benchmark;
    if(argc==3&&!strcmp(argv[1],"--repeats"))reps=(unsigned)strtoul(argv[2],0,10);
    else if(argc!=1)return 2;
    if(reps<3||reps>15||!(reps&1u))return 2;
    if(!check_gates()||!check_cpu())return 1;
    printf("{\"type\":\"tile_pool_header\",\"workers\":%d,\"tile_chunk\":%d,\"parallel_threshold_tiles\":8192,"
      "\"strategy\":\"cyclic static tile chunks within each node; preserve compact 3-slot graph storage\"}\n",WORKERS,MF_TILE_CHUNK);
    const size_t sizes[]={65536,262144,524288,1048576};
    for(size_t i=0;i<sizeof(sizes)/sizeof(sizes[0]);i++)if(!run_case(sizes[i],reps))return 1;
    return 0;
}
