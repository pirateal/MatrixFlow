#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_NODES 64
#define LANES 64
#define MAX_EVENTS 256

typedef enum { NODE_INPUT=0, NODE_LUT2=1 } node_kind;
typedef struct {
    node_kind kind;
    int in0, in1;
    uint8_t truth;
    uint64_t value;
    unsigned arrivals;
    unsigned fanout;
    int ready;
} cell;
typedef struct { unsigned ndim; size_t dim[6]; } topology;
typedef struct { unsigned x[6]; } coord;

static cell net[MAX_NODES];
static unsigned count;
static int outputs[5];

static int add_input(uint64_t value) {
    if(count>=MAX_NODES) return -1;
    unsigned id=count++;
    net[id]=(cell){.kind=NODE_INPUT,.in0=-1,.in1=-1,.value=value,.ready=1};
    return (int)id;
}
static int add_lut(int a,int b,uint8_t truth) {
    if(count>=MAX_NODES || a<0 || b<0) return -1;
    unsigned id=count++;
    net[id]=(cell){.kind=NODE_LUT2,.in0=a,.in1=b,.truth=truth};
    net[a].fanout++; net[b].fanout++;
    return (int)id;
}
static uint64_t eval_lut(uint8_t truth,uint64_t a,uint64_t b) {
    uint64_t out=0;
    for(unsigned k=0;k<LANES;k++){
        unsigned ix=(unsigned)((a>>k)&1u)|((unsigned)((b>>k)&1u)<<1);
        out|=(uint64_t)((truth>>ix)&1u)<<k;
    }
    return out;
}
static int compile_adder4(const uint64_t a[4],const uint64_t b[4]) {
    memset(net,0,sizeof(net)); count=0;
    int ai[4],bi[4],carry=add_input(0);
    for(unsigned i=0;i<4;i++){ai[i]=add_input(a[i]);bi[i]=add_input(b[i]);}
    for(unsigned i=0;i<4;i++){
        int x=add_lut(ai[i],bi[i],0x6);
        outputs[i]=add_lut(x,carry,0x6);
        int ab=add_lut(ai[i],bi[i],0x8);
        int xc=add_lut(x,carry,0x8);
        carry=add_lut(ab,xc,0xe);
        if(outputs[i]<0||carry<0)return 0;
    }
    outputs[4]=carry;
    return 1;
}

/* Token-driven dataflow: a cell fires once when both input tokens arrive.
   No global tick, cycle counter, clock phase or edge scheduler exists. */
static int run_dataflow(unsigned *fired_out) {
    unsigned queue[MAX_EVENTS],head=0,tail=0,fired=0;
    for(unsigned i=0;i<count;i++) if(net[i].kind==NODE_INPUT) queue[tail++]=i;
    while(head<tail){
        unsigned id=queue[head++]; fired++;
        for(unsigned j=0;j<count;j++){
            if(net[j].kind!=NODE_LUT2||net[j].ready)continue;
            if(net[j].in0==(int)id||net[j].in1==(int)id)net[j].arrivals++;
            if(net[j].arrivals==2){
                net[j].value=eval_lut(net[j].truth,net[net[j].in0].value,net[net[j].in1].value);
                net[j].ready=1;
                if(tail>=MAX_EVENTS)return 0;
                queue[tail++]=j;
            }
        }
    }
    *fired_out=fired;
    for(unsigned i=0;i<count;i++)if(!net[i].ready)return 0;
    return 1;
}
static coord place(unsigned index,const topology*t){
    coord c={{0}}; size_t v=index;
    for(unsigned d=0;d<t->ndim;d++){c.x[d]=(unsigned)(v%t->dim[d]);v/=t->dim[d];}
    return c;
}
static unsigned route_hops(unsigned a,unsigned b,const topology*t){
    coord x=place(a,t),y=place(b,t);unsigned hops=0;
    for(unsigned d=0;d<t->ndim;d++){
        unsigned delta=x.x[d]>y.x[d]?x.x[d]-y.x[d]:y.x[d]-x.x[d];
        unsigned wrap=(unsigned)t->dim[d]-delta;
        hops+=delta<wrap?delta:wrap;
    }
    return hops;
}
static unsigned routing_cost(const topology*t){
    unsigned cost=0;
    for(unsigned i=0;i<count;i++)if(net[i].kind==NODE_LUT2){
        cost+=route_hops((unsigned)net[i].in0,i,t);
        cost+=route_hops((unsigned)net[i].in1,i,t);
    }
    return cost;
}
static int run_profile(const char*name,const topology*t,const uint64_t a[4],const uint64_t b[4],const uint64_t expected[5]){
    if(!compile_adder4(a,b))return 0;
    unsigned fired=0;
    if(!run_dataflow(&fired))return 0;
    unsigned routes=routing_cost(t);
    for(unsigned i=0;i<5;i++)if(net[outputs[i]].value!=expected[i])return 0;
    printf("{\"layout\":\"%s\",\"dimensions\":%u,\"cells\":%u,\"fired_tokens\":%u,\"route_hops\":%u,\"clock_cycles\":0,\"exact_match\":true}\n",name,t->ndim,count,fired,routes);
    return 1;
}
int main(void){
    const topology t1={1,{64}},t2={2,{8,8}},t3={3,{4,4,4}},t6={6,{2,2,2,2,2,2}};
    for(unsigned batch=0;batch<4;batch++){
        uint64_t a[4]={0},b[4]={0},expected[5]={0};
        for(unsigned lane=0;lane<LANES;lane++){
            unsigned pair=batch*LANES+lane,av=pair/16,bv=pair%16;
            for(unsigned bit=0;bit<4;bit++){
                a[bit]|=(uint64_t)((av>>bit)&1u)<<lane;
                b[bit]|=(uint64_t)((bv>>bit)&1u)<<lane;
            }
            unsigned sum=av+bv;
            for(unsigned bit=0;bit<4;bit++)expected[bit]|=(uint64_t)((sum>>bit)&1u)<<lane;
            expected[4]|=(uint64_t)((sum>>4)&1u)<<lane;
        }
        if(!run_profile("1D",&t1,a,b,expected)||!run_profile("2D",&t2,a,b,expected)||
           !run_profile("3D",&t3,a,b,expected)||!run_profile("6D",&t6,a,b,expected)){
            puts("{\"status\":\"FAIL\"}");return 1;
        }
    }
    puts("{\"test\":\"matrixflow_event_driven_fp4_netlist\",\"status\":\"PASS\",\"coverage\":\"all 256 four-bit operand pairs, four 64-lane batches, four placement topologies\",\"execution_model\":\"token-driven dataflow; no clock cycles\"}");
    return 0;
}
