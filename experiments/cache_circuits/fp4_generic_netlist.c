#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_GATES 160
#define MAX_WIRES (MAX_GATES + 16)
#define INPUTS 10
#define OUTPUTS 4
#define PROFILES 6

/* Four-bit LUT2 descriptor; truth-table address is (A << 1) | B. */
typedef struct { uint16_t a,b; uint8_t lut; } gate;
typedef struct { unsigned n; gate g[MAX_GATES]; uint16_t out[OUTPUTS]; } graph;
typedef struct { unsigned n,order[MAX_GATES]; } program;
typedef struct { uint64_t in[INPUTS],out[OUTPUTS]; } tile64;

static const size_t logical_sizes[PROFILES]={4096u,16384u,65536u,262144u,1048576u,4194304u};
static inline uint64_t eval_lut2(uint64_t a,uint64_t b,uint8_t t){
    uint64_t r=0;
    if(t&1u)r|=~a&~b;
    if(t&2u)r|=~a&b;
    if(t&4u)r|=a&~b;
    if(t&8u)r|=a&b;
    return r;
}
static uint16_t add_gate(graph *g,uint16_t a,uint16_t b,uint8_t lut){
    if(g->n>=MAX_GATES)exit(10);
    unsigned i=g->n++;
    g->g[i]=(gate){a,b,lut};
    return (uint16_t)(INPUTS+i);
}
static uint16_t inv(graph*g,uint16_t a,uint16_t zero){return add_gate(g,a,zero,0x3);}
static uint16_t land(graph*g,uint16_t a,uint16_t b){return add_gate(g,a,b,0x8);}
static uint16_t lor(graph*g,uint16_t a,uint16_t b){return add_gate(g,a,b,0xE);}
static uint16_t lxor(graph*g,uint16_t a,uint16_t b){return add_gate(g,a,b,0x6);}
static uint16_t build_alu(graph *g){
    memset(g,0,sizeof(*g));
    uint16_t a[4]={0,1,2,3},b[4]={4,5,6,7},op0=8,op1=9;
    uint16_t zero=add_gate(g,op0,op1,0x0);
    uint16_t p[4],gen[4],sum[4],bor[4],carry=zero;
    for(unsigned k=0;k<4;k++){
        p[k]=lxor(g,a[k],b[k]);
        gen[k]=land(g,a[k],b[k]);
        sum[k]=lxor(g,p[k],carry);
        uint16_t pc=land(g,p[k],carry);
        carry=lor(g,gen[k],pc);
        bor[k]=lor(g,a[k],b[k]);
    }
    uint16_t nop0=inv(g,op0,zero),nop1=inv(g,op1,zero);
    uint16_t dec[4]={land(g,nop1,nop0),land(g,nop1,op0),
                     land(g,op1,nop0),land(g,op1,op0)};
    for(unsigned k=0;k<4;k++){
        uint16_t t0=land(g,dec[0],sum[k]),t1=land(g,dec[1],p[k]);
        uint16_t t2=land(g,dec[2],gen[k]),t3=land(g,dec[3],bor[k]);
        g->out[k]=lor(g,lor(g,t0,t1),lor(g,t2,t3));
    }
    return (uint16_t)g->n;
}
static int compile_graph(const graph*g,program*p){
    if(!g||!p||g->n>MAX_GATES)return 0;
    uint8_t done[MAX_GATES]={0};p->n=0;
    for(unsigned pass=0;pass<g->n;pass++){
        int progress=0;
        for(unsigned i=0;i<g->n;i++){
            if(done[i])continue;
            uint16_t w[2]={g->g[i].a,g->g[i].b};int ready=1;
            for(unsigned q=0;q<2;q++){
                if(w[q]<INPUTS)continue;
                unsigned dep=(unsigned)w[q]-INPUTS;
                if(dep>=g->n||!done[dep]){ready=0;break;}
            }
            if(ready){done[i]=1;p->order[p->n++]=i;progress=1;}
        }
        if(!progress){fprintf(stderr,"compile stalled pass=%u nodes=%u\\n",pass,g->n);for(unsigned k=0;k<g->n;k++)if(!done[k])fprintf(stderr," pending node=%u a=%u b=%u\\n",k,g->g[k].a,g->g[k].b);return 0;}
    }
    for(unsigned i=0;i<OUTPUTS;i++){
        if(g->out[i]>=INPUTS+g->n){fprintf(stderr,"output wire invalid index=%u wire=%u n=%u\\n",i,g->out[i],g->n);return 0;}
        if(g->out[i]>=INPUTS&&!done[g->out[i]-INPUTS]){fprintf(stderr,"output producer missing index=%u wire=%u\\n",i,g->out[i]);return 0;}
    }
    return p->n==g->n;
}
static void reverse_node_order(graph*g){
    graph old=*g;unsigned n=g->n;
    for(unsigned i=0;i<n;i++){
        unsigned oldi=n-1u-i;g->g[i]=old.g[oldi];
        uint16_t *w[2]={&g->g[i].a,&g->g[i].b};
        for(unsigned k=0;k<2;k++)if(*w[k]>=INPUTS)
            *w[k]=(uint16_t)(INPUTS+n-1u-(*w[k]-INPUTS));
    }
    for(unsigned k=0;k<OUTPUTS;k++)if(g->out[k]>=INPUTS)
        g->out[k]=(uint16_t)(INPUTS+n-1u-(g->out[k]-INPUTS));
}
static void eval_tile(const graph*g,const program*p,tile64*t){
    uint64_t w[MAX_WIRES]={0};
    for(unsigned i=0;i<INPUTS;i++)w[i]=t->in[i];
    for(unsigned q=0;q<p->n;q++){
        unsigned i=p->order[q];const gate*x=&g->g[i];
        w[INPUTS+i]=eval_lut2(w[x->a],w[x->b],x->lut);
    }
    for(unsigned i=0;i<OUTPUTS;i++)t->out[i]=w[g->out[i]];
}
static void eval_tiles(const graph*g,const program*p,tile64*t,size_t n){
    for(size_t i=0;i<n;i++)eval_tile(g,p,&t[i]);
}
static uint8_t refalu(uint8_t a,uint8_t b,uint8_t op){
    switch(op&3u){case 0:return(uint8_t)((a+b)&15u);
      case 1:return(uint8_t)(a^b);case 2:return(uint8_t)(a&b);
      default:return(uint8_t)(a|b);}
}
static void reference(const uint8_t*a,const uint8_t*b,const uint8_t*op,uint8_t*out,size_t n){
    for(size_t i=0;i<n;i++)out[i]=refalu(a[i],b[i],op[i]);
}
static void pack(tile64*t,size_t nt,const uint8_t*a,const uint8_t*b,const uint8_t*op,size_t n){
    memset(t,0,nt*sizeof(*t));
    for(size_t i=0;i<n;i++){
        size_t q=i/64u;uint64_t m=UINT64_C(1)<<(i%64u);
        for(unsigned k=0;k<4;k++){
            if((a[i]>>k)&1u)t[q].in[k]|=m;
            if((b[i]>>k)&1u)t[q].in[4+k]|=m;
        }
        if(op[i]&1u)t[q].in[8]|=m;
        if(op[i]&2u)t[q].in[9]|=m;
    }
}
static void unpack(const tile64*t,uint8_t*out,size_t n){
    for(size_t i=0;i<n;i++){
        size_t q=i/64u;unsigned lane=(unsigned)(i%64u);uint8_t v=0;
        for(unsigned k=0;k<4;k++)v|=(uint8_t)(((t[q].out[k]>>lane)&1u)<<k);
        out[i]=v;
    }
}
static double now_ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return(double)t.tv_sec*1e9+t.tv_nsec;}
static int cmpd(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return(x>y)-(x<y);}
static uint64_t hash8(const uint8_t*p,size_t n){uint64_t h=UINT64_C(1469598103934665603);for(size_t i=0;i<n;i++){h^=p[i];h*=UINT64_C(1099511628211);}return h;}
static double bench_ref(const uint8_t*a,const uint8_t*b,const uint8_t*op,uint8_t*out,size_t n,unsigned target,unsigned reps,double*mn,double*mx,unsigned long long*passes_out){
    double cal[5],tm[15];for(unsigned i=0;i<5;i++){double s=now_ns();reference(a,b,op,out,n);cal[i]=now_ns()-s;}
    qsort(cal,5,sizeof(double),cmpd);unsigned long long passes=(unsigned long long)((target*1e6)/(cal[2]>1?cal[2]:1));if(!passes)passes=1;
    for(unsigned i=0;i<reps;i++){double s=now_ns();for(unsigned long long q=0;q<passes;q++)reference(a,b,op,out,n);tm[i]=now_ns()-s;}
    qsort(tm,reps,sizeof(double),cmpd);*mn=tm[0];*mx=tm[reps-1];*passes_out=passes;return tm[reps/2];
}
static double bench_graph(const graph*g,const program*p,tile64*t,size_t nt,unsigned target,unsigned reps,double*mn,double*mx,unsigned long long*passes_out){
    double cal[5],tm[15];for(unsigned i=0;i<5;i++){double s=now_ns();eval_tiles(g,p,t,nt);cal[i]=now_ns()-s;}
    qsort(cal,5,sizeof(double),cmpd);unsigned long long passes=(unsigned long long)((target*1e6)/(cal[2]>1?cal[2]:1));if(!passes)passes=1;
    for(unsigned i=0;i<reps;i++){double s=now_ns();for(unsigned long long q=0;q<passes;q++)eval_tiles(g,p,t,nt);tm[i]=now_ns()-s;}
    qsort(tm,reps,sizeof(double),cmpd);*mn=tm[0];*mx=tm[reps-1];*passes_out=passes;return tm[reps/2];
}
static int validate(void){
    graph g;build_alu(&g);program p;
    if(!compile_graph(&g,&p)){fprintf(stderr,"compile original graph failed; nodes=%u\\n",g.n);return 0;}
    graph rev=g;reverse_node_order(&rev);program rp;
    if(!compile_graph(&rev,&rp)){fprintf(stderr,"compile reversed graph failed; nodes=%u\\n",rev.n);return 0;}
    graph cyclic=g;cyclic.g[0].a=(uint16_t)(INPUTS+0u);program bad;
    if(compile_graph(&cyclic,&bad)){fprintf(stderr,"cycle was not rejected\\n");return 0;}
    for(unsigned base=0;base<1024;base+=64){
        tile64 t={0};
        for(unsigned lane=0;lane<64;lane++){
            unsigned v=base+lane,op=v/256u,a=(v/16u)&15u,b=v&15u;
            for(unsigned k=0;k<4;k++){
                if((a>>k)&1u)t.in[k]|=UINT64_C(1)<<lane;
                if((b>>k)&1u)t.in[4+k]|=UINT64_C(1)<<lane;
            }
            if(op&1u)t.in[8]|=UINT64_C(1)<<lane;
            if(op&2u)t.in[9]|=UINT64_C(1)<<lane;
        }
        eval_tile(&rev,&rp,&t);
        for(unsigned lane=0;lane<64;lane++){
            unsigned v=base+lane,op=v/256u,a=(v/16u)&15u,b=v&15u;uint8_t out=0;
            for(unsigned k=0;k<4;k++)out|=(uint8_t)(((t.out[k]>>lane)&1u)<<k);
            if(out!=refalu((uint8_t)a,(uint8_t)b,(uint8_t)op)){fprintf(stderr,"mismatch base=%u lane=%u a=%u b=%u op=%u got=%u want=%u\\n",base,lane,a,b,op,out,refalu((uint8_t)a,(uint8_t)b,(uint8_t)op));return 0;}
        }
    }
    printf("{\"type\":\"correctness\",\"gate_nodes\":%u,\"input_wires\":%u,\"output_wires\":%u,\"cases\":1024,\"reversed_node_order\":true,\"cycle_rejected\":true,\"status\":\"PASS\"}\n",g.n,INPUTS,OUTPUTS);
    return 1;
}
static int benchmark(const graph*g,const program*p,unsigned target,unsigned reps){
    for(unsigned z=0;z<PROFILES;z++){
        size_t logical=logical_sizes[z],n=logical/4u,nt=n/64u;
        uint8_t*a=malloc(n),*b=malloc(n),*op=malloc(n),*ref=malloc(n),*got=malloc(n);
        tile64*t=calloc(nt,sizeof(*t));uint32_t x=0x8f31a5c7u;
        if(!a||!b||!op||!ref||!got||!t)return 0;
        for(size_t i=0;i<n;i++){x^=x<<13;x^=x>>17;x^=x<<5;a[i]=(uint8_t)(x&15u);x^=x<<13;x^=x>>17;x^=x<<5;b[i]=(uint8_t)(x&15u);x^=x<<13;x^=x>>17;x^=x<<5;op[i]=(uint8_t)(x&3u);}
        reference(a,b,op,ref,n);pack(t,nt,a,b,op,n);eval_tiles(g,p,t,nt);unpack(t,got,n);
        if(memcmp(ref,got,n)||hash8(ref,n)!=hash8(got,n))return 0;
        uint64_t h=hash8(ref,n);double lo,hi;unsigned long long passes;
        double med=bench_ref(a,b,op,ref,n,target,reps,&lo,&hi,&passes);
        printf("{\"type\":\"bench\",\"backend\":\"scalar_reference\",\"logical_input_bytes\":%zu,\"lanes\":%zu,\"resident_bytes\":%zu,\"passes\":%llu,\"median_ns\":%.0f,\"min_ns\":%.0f,\"max_ns\":%.0f,\"lane_results_s\":%.3f,\"checksum\":\"%016" PRIx64 "\"}\n",logical,n,logical,passes,med,lo,hi,(double)n*passes/(med/1e9),h);
        med=bench_graph(g,p,t,nt,target,reps,&lo,&hi,&passes);unpack(t,got,n);
        if(hash8(got,n)!=h)return 0;
        printf("{\"type\":\"bench\",\"backend\":\"generic_fp4_netlist64\",\"logical_input_bytes\":%zu,\"lanes\":%zu,\"resident_bytes\":%zu,\"passes\":%llu,\"median_ns\":%.0f,\"min_ns\":%.0f,\"max_ns\":%.0f,\"lane_results_s\":%.3f,\"checksum\":\"%016" PRIx64 "\"}\n",logical,n,nt*sizeof(*t),passes,med,lo,hi,(double)n*passes/(med/1e9),h);
        free(a);free(b);free(op);free(ref);free(got);free(t);
    }return 1;
}
int main(int argc,char**argv){
    unsigned target=20,reps=7;
    for(int i=1;i<argc;i++){if(!strcmp(argv[i],"--target-ms")&&i+1<argc)target=(unsigned)strtoul(argv[++i],0,10);else if(!strcmp(argv[i],"--repeats")&&i+1<argc)reps=(unsigned)strtoul(argv[++i],0,10);else return 2;}
    if(target<5||target>500||reps<3||reps>15||!(reps&1u))return 2;
    graph g;build_alu(&g);program p;
    if(!compile_graph(&g,&p)){fprintf(stderr,"main compile failed nodes=%u\\n",g.n);return 1;}\n    if(!validate()){fprintf(stderr,"netlist compiler/correctness failure\\n");return 1;}
    printf("{\"type\":\"header\",\"schema\":\"matrixflow-fp4-generic-netlist-v1\",\"gate_encoding\":\"4-bit LUT2\",\"compiled_gate_nodes\":%u,\"topological_order_entries\":%u,\"tile_lanes\":64,\"target_ms\":%u,\"repeats\":%u}\n",g.n,p.n,target,reps);
    return benchmark(&g,&p,target,reps)?0:1;
}
