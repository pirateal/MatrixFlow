#define MATRIXFLOW_FP4_LIBRARY
#include "../cache_circuits/fp4_logic_fabric.c"
#include <pthread.h>

enum { GN=7, IN=-1 };
typedef struct { int8_t a,b; } node_def;
typedef struct { uint64_t b[4],op0,op1; } node_const;
typedef struct {
    unsigned node; size_t nt,n;
    const uint64_t (*input)[4]; const node_const *constants;
    tile *nodes;
} node_task;
static const node_def g[GN]={{IN,IN},{IN,IN},{0,IN},{1,IN},{0,1},{2,3},{4,5}};
static const unsigned order_compact[GN]={0,1,4,2,3,5,6};
static const unsigned compact_slot[GN]={0,1,0,1,2,0,2};
static const unsigned level_nodes[4][3]={{0,1,0},{2,3,4},{5,0,0},{6,0,0}};
static const unsigned level_count[4]={2,3,1,1};

static uint64_t prng(uint64_t *s){*s^=*s<<13;*s^=*s>>7;*s^=*s<<17;return *s;}
static void pack_input_planes(uint64_t (*p)[4],const uint8_t *a,size_t n){
    size_t nt=(n+63u)/64u;memset(p,0,nt*sizeof(*p));
    for(size_t i=0;i<n;i++)for(unsigned k=0;k<4;k++)
        if((a[i]>>k)&1u)p[i/64u][k]|=UINT64_C(1)<<(i%64u);
}
static void pack_constants(node_const *p,const uint8_t *bs,const uint8_t *ops,size_t n){
    size_t nt=(n+63u)/64u;memset(p,0,(size_t)GN*nt*sizeof(*p));
    for(unsigned d=0;d<GN;d++)for(size_t i=0;i<n;i++){
        node_const *c=&p[(size_t)d*nt+i/64u];uint64_t m=UINT64_C(1)<<(i%64u);
        if(g[d].b==IN)for(unsigned k=0;k<4;k++)if((bs[(size_t)d*n+i]>>k)&1u)c->b[k]|=m;
        if(ops[(size_t)d*n+i]&1u)c->op0|=m;
        if(ops[(size_t)d*n+i]&2u)c->op1|=m;
    }
}
static void unpack_node(const tile *t,uint8_t *o,size_t n){
    for(size_t i=0;i<n;i++){uint8_t v=0;size_t q=i/64u;unsigned b=(unsigned)(i%64u);
        for(unsigned k=0;k<4;k++)v|=(uint8_t)(((t[q].out[k]>>b)&1u)<<k);
        o[i]=v;
    }
}
static void scalar_graph(const uint8_t *input,const uint8_t *bs,const uint8_t *ops,
                         uint8_t *out[GN],size_t n){
    for(unsigned p=0;p<GN;p++){unsigned d=order_compact[p];
        for(size_t i=0;i<n;i++){
            uint8_t a=g[d].a==IN?input[i]:out[(unsigned)g[d].a][i];
            uint8_t b=g[d].b==IN?bs[(size_t)d*n+i]:out[(unsigned)g[d].b][i];
            out[d][i]=refalu(a,b,ops[(size_t)d*n+i]);
        }
    }
}
static void run_compact(const uint8_t *input,const node_const *pc,uint64_t (*ip)[4],
                        tile *slots,size_t nt,size_t n,uint8_t *out){
    pack_input_planes(ip,input,n);
    for(unsigned p=0;p<GN;p++){unsigned d=order_compact[p],dst=compact_slot[d];
        for(size_t q=0;q<nt;q++){
            tile *t=&slots[(size_t)dst*nt+q];const node_const *c=&pc[(size_t)d*nt+q];
            if(g[d].a==IN)memcpy(t->a,ip[q],sizeof(t->a));
            else memcpy(t->a,slots[(size_t)compact_slot[(unsigned)g[d].a]*nt+q].out,sizeof(t->a));
            if(g[d].b==IN)memcpy(t->b,c->b,sizeof(t->b));
            else memcpy(t->b,slots[(size_t)compact_slot[(unsigned)g[d].b]*nt+q].out,sizeof(t->b));
            t->op0=c->op0;t->op1=c->op1;
        }
        bitslice_run(&slots[(size_t)dst*nt],nt);
    }
    unpack_node(&slots[(size_t)compact_slot[6]*nt],out,n);
}
static void node_worker_body(const node_task *x){
    unsigned d=x->node;
    for(size_t q=0;q<x->nt;q++){
        tile *t=&x->nodes[(size_t)d*x->nt+q];
        const node_const *c=&x->constants[(size_t)d*x->nt+q];
        if(g[d].a==IN)memcpy(t->a,x->input[q],sizeof(t->a));
        else memcpy(t->a,x->nodes[(size_t)(unsigned)g[d].a*x->nt+q].out,sizeof(t->a));
        if(g[d].b==IN)memcpy(t->b,c->b,sizeof(t->b));
        else memcpy(t->b,x->nodes[(size_t)(unsigned)g[d].b*x->nt+q].out,sizeof(t->b));
        t->op0=c->op0;t->op1=c->op1;
    }
    bitslice_run(&x->nodes[(size_t)d*x->nt],x->nt);
}
static void *node_worker(void *arg){node_worker_body((const node_task*)arg);return NULL;}
static int run_levels(const uint8_t *input,const node_const *pc,uint64_t (*ip)[4],
                      tile *nodes,size_t nt,size_t n,uint8_t *out,int parallel){
    node_task tasks[GN];pthread_t threads[GN];
    pack_input_planes(ip,input,n);
    for(unsigned l=0;l<4;l++){
        unsigned count=level_count[l],created=0;
        for(unsigned j=0;j<count;j++){
            unsigned d=level_nodes[l][j];
            tasks[j]=(node_task){d,nt,n,(const uint64_t (*)[4])ip,pc,nodes};
        }
        if(!parallel||count==1){
            for(unsigned j=0;j<count;j++)node_worker_body(&tasks[j]);
        }else{
            for(unsigned j=0;j<count;j++){
                if(pthread_create(&threads[j],NULL,node_worker,&tasks[j])!=0){
                    for(unsigned k=0;k<created;k++)pthread_join(threads[k],NULL);
                    return 0;
                }
                created++;
            }
            for(unsigned j=0;j<created;j++)if(pthread_join(threads[j],NULL)!=0)return 0;
        }
    }
    unpack_node(&nodes[(size_t)6*nt],out,n);return 1;
}

typedef struct worker_pool worker_pool;
typedef struct { worker_pool *pool; unsigned id; } pool_arg;
struct worker_pool {
    pthread_mutex_t mutex;
    pthread_cond_t work_cv,done_cv;
    pthread_t threads[3]; pool_arg args[3]; unsigned created;
    unsigned generation,task_count,pending; int stop;
    node_task tasks[3];
};
static void *pool_worker(void *arg){
    pool_arg *a=(pool_arg*)arg;worker_pool *p=a->pool;unsigned seen=0;
    pthread_mutex_lock(&p->mutex);
    for(;;){
        while(p->generation==seen&&!p->stop)pthread_cond_wait(&p->work_cv,&p->mutex);
        if(p->stop)break;
        seen=p->generation;
        if(a->id<p->task_count){
            node_task task=p->tasks[a->id];
            pthread_mutex_unlock(&p->mutex);
            node_worker_body(&task);
            pthread_mutex_lock(&p->mutex);
            if(--p->pending==0)pthread_cond_signal(&p->done_cv);
        }
    }
    pthread_mutex_unlock(&p->mutex);return NULL;
}
static int pool_init(worker_pool *p){
    memset(p,0,sizeof(*p));
    if(pthread_mutex_init(&p->mutex,NULL))return 0;
    if(pthread_cond_init(&p->work_cv,NULL)){pthread_mutex_destroy(&p->mutex);return 0;}
    if(pthread_cond_init(&p->done_cv,NULL)){
        pthread_cond_destroy(&p->work_cv);pthread_mutex_destroy(&p->mutex);return 0;
    }
    for(unsigned i=0;i<3;i++){
        p->args[i]=(pool_arg){p,i};
        if(pthread_create(&p->threads[i],NULL,pool_worker,&p->args[i])!=0){
            pthread_mutex_lock(&p->mutex);p->stop=1;pthread_cond_broadcast(&p->work_cv);pthread_mutex_unlock(&p->mutex);
            for(unsigned j=0;j<p->created;j++)pthread_join(p->threads[j],NULL);
            pthread_cond_destroy(&p->done_cv);pthread_cond_destroy(&p->work_cv);pthread_mutex_destroy(&p->mutex);return 0;
        }
        p->created++;
    }
    return 1;
}
static int pool_dispatch(worker_pool *p,const node_task *tasks,unsigned count){
    if(count>3)return 0;
    pthread_mutex_lock(&p->mutex);
    for(unsigned i=0;i<count;i++)p->tasks[i]=tasks[i];
    p->task_count=count;p->pending=count;p->generation++;
    pthread_cond_broadcast(&p->work_cv);
    while(p->pending)pthread_cond_wait(&p->done_cv,&p->mutex);
    pthread_mutex_unlock(&p->mutex);return 1;
}
static void pool_destroy(worker_pool *p){
    pthread_mutex_lock(&p->mutex);p->stop=1;pthread_cond_broadcast(&p->work_cv);pthread_mutex_unlock(&p->mutex);
    for(unsigned i=0;i<p->created;i++)pthread_join(p->threads[i],NULL);
    pthread_cond_destroy(&p->done_cv);pthread_cond_destroy(&p->work_cv);pthread_mutex_destroy(&p->mutex);
}
static int run_levels_pool(const uint8_t *input,const node_const *pc,uint64_t (*ip)[4],
                           tile *nodes,size_t nt,size_t n,uint8_t *out,worker_pool *pool){
    node_task tasks[3];pack_input_planes(ip,input,n);
    for(unsigned l=0;l<4;l++){
        unsigned count=level_count[l];
        for(unsigned j=0;j<count;j++){
            unsigned d=level_nodes[l][j];
            tasks[j]=(node_task){d,nt,n,(const uint64_t (*)[4])ip,pc,nodes};
        }
        if(count==1)node_worker_body(&tasks[0]);
        else if(!pool_dispatch(pool,tasks,count))return 0;
    }
    unpack_node(&nodes[(size_t)6*nt],out,n);return 1;
}

static int run_case(size_t n,unsigned reps){
    size_t nt=(n+63u)/64u,bytes=(size_t)GN*n;
    uint8_t *input=malloc(n),*bs=malloc(bytes),*ops=malloc(bytes),*out=malloc(n),*scratch=malloc(n);
    uint8_t *scalar[GN];for(unsigned d=0;d<GN;d++)scalar[d]=malloc(n);
    node_const *pc=calloc((size_t)GN*nt,sizeof(*pc));
    tile *compact=calloc((size_t)3*nt,sizeof(tile)),*full_serial=calloc((size_t)GN*nt,sizeof(tile));
    tile *parallel=calloc((size_t)GN*nt,sizeof(tile)),*pooled=calloc((size_t)GN*nt,sizeof(tile));
    uint64_t (*ip)[4]=calloc(nt,sizeof(*ip));
    if(!input||!bs||!ops||!out||!scratch||!pc||!compact||!full_serial||!parallel||!pooled||!ip)return 0;
    for(unsigned d=0;d<GN;d++)if(!scalar[d])return 0;
    uint64_t seed=UINT64_C(0x6a09e667f3bcc909);
    for(size_t i=0;i<n;i++)input[i]=(uint8_t)(prng(&seed)&15u);
    for(unsigned d=0;d<GN;d++)for(size_t i=0;i<n;i++){
        bs[(size_t)d*n+i]=(uint8_t)(prng(&seed)&15u);
        ops[(size_t)d*n+i]=(uint8_t)(prng(&seed)&3u);
    }
    double t=now_ns();pack_constants(pc,bs,ops,n);double prep=now_ns()-t;
    worker_pool pool;double pool_init_start=now_ns();if(!pool_init(&pool))return 0;double pool_init_ns=now_ns()-pool_init_start;
    double st[15],ct[15],ft[15],pt[15],poolt[15];uint64_t sum=0;
    for(unsigned r=0;r<reps;r++){
        t=now_ns();scalar_graph(input,bs,ops,scalar,n);st[r]=now_ns()-t;
        t=now_ns();run_compact(input,pc,ip,compact,nt,n,out);ct[r]=now_ns()-t;
        if(memcmp(out,scalar[6],n))return 0;
        t=now_ns();if(!run_levels(input,pc,ip,full_serial,nt,n,out,0))return 0;ft[r]=now_ns()-t;
        if(memcmp(out,scalar[6],n))return 0;
        t=now_ns();if(!run_levels(input,pc,ip,parallel,nt,n,out,1))return 0;pt[r]=now_ns()-t;
        if(memcmp(out,scalar[6],n))return 0;
        for(unsigned d=0;d<GN;d++){
            unpack_node(&parallel[(size_t)d*nt],scratch,n);
            if(memcmp(scratch,scalar[d],n)){
                fprintf(stderr,"parallel node mismatch %u lanes=%zu\n",d,n);return 0;
            }
        }
                t=now_ns();if(!run_levels_pool(input,pc,ip,pooled,nt,n,out,&pool))return 0;poolt[r]=now_ns()-t;
        if(memcmp(out,scalar[6],n))return 0;
        for(unsigned d=0;d<GN;d++){
            unpack_node(&pooled[(size_t)d*nt],scratch,n);
            if(memcmp(scratch,scalar[d],n)){
                fprintf(stderr,"pool node mismatch %u lanes=%zu\n",d,n);return 0;
            }
        }
        sum=hash8(out,n);
    }
    pool_destroy(&pool);
    qsort(st,reps,sizeof(double),cmpd);qsort(ct,reps,sizeof(double),cmpd);
    qsort(ft,reps,sizeof(double),cmpd);qsort(pt,reps,sizeof(double),cmpd);qsort(poolt,reps,sizeof(double),cmpd);
    double sm=st[reps/2],cm=ct[reps/2],fm=ft[reps/2],pm=pt[reps/2],ppm=poolt[reps/2];
    printf("{\"type\":\"parallel_graph\",\"lanes\":%zu,\"prep_ns\":%.0f,"
      "\"scalar_ns\":%.0f,\"compact_3slot_ns\":%.0f,\"full_serial_7slot_ns\":%.0f,"
      "\"parallel_7slot_ns\":%.0f,\"parallel_vs_full_serial\":%.6f,"
      "\"parallel_vs_compact\":%.6f,\"pool_init_ns\":%.0f,\"persistent_pool_7slot_ns\":%.0f,"
      "\"pool_vs_full_serial\":%.6f,\"pool_vs_compact\":%.6f,\"compact_bytes\":%zu,\"parallel_bytes\":%zu,"
      "\"checksum\":\"%016" PRIx64 "\",\"status\":\"PASS\"}\n",
      n,prep,sm,cm,fm,pm,fm/pm,cm/pm,pool_init_ns,ppm,fm/ppm,cm/ppm,
      (size_t)3*nt*sizeof(tile),(size_t)GN*nt*sizeof(tile),sum);
    for(unsigned d=0;d<GN;d++)free(scalar[d]);
    free(input);free(bs);free(ops);free(out);free(scratch);free(pc);
    free(compact);free(full_serial);free(parallel);free(pooled);free(ip);return 1;
}
int main(int argc,char **argv){
    unsigned reps=7;(void)benchmark;
    if(argc==3&&!strcmp(argv[1],"--repeats"))reps=(unsigned)strtoul(argv[2],0,10);
    else if(argc!=1)return 2;
    if(reps<3||reps>15||!(reps&1u))return 2;
    if(!check_gates()||!check_cpu())return 1;
    puts("{\"type\":\"parallel_graph_header\",\"levels\":[[0,1],[2,3,4],[5],[6]],"
      "\"parallelism\":\"per-level pthread creation plus persistent three-worker pool; dispatch and synchronization included\"}");
    const size_t sizes[]={65536,262144,1048576};
    for(size_t i=0;i<sizeof(sizes)/sizeof(sizes[0]);i++)if(!run_case(sizes[i],reps))return 1;
    return 0;
}
