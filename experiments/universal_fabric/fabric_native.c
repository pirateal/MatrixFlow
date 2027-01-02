/* MatrixFlow Universal Fabric native C11 prototype.
 * CPU-only LUT2 graph, packed 4-bit truth-table descriptors, event propagation.
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define MAX_NODES 512
#define MAX_WIRES (MAX_NODES + 64)
#define MAX_EDGES (MAX_NODES * 2)
#define MAX_OUTPUTS 16

typedef struct { uint16_t a, b; } Node;
typedef struct {
    uint16_t input_count, node_count, output_count;
    Node nodes[MAX_NODES];
    uint8_t lut_packed[(MAX_NODES + 1) / 2];
    uint16_t output_wire[MAX_OUTPUTS];
} Fabric;
typedef struct {
    uint16_t fanout_offset[MAX_WIRES + 1];
    uint16_t fanout_nodes[MAX_EDGES];
    uint16_t fanout_count;
    uint8_t pending[MAX_NODES];
} Compiled;

static void lut_set(Fabric *f, unsigned i, uint8_t truth) {
    uint8_t *p = &f->lut_packed[i >> 1];
    if (i & 1) *p = (uint8_t)((*p & 0x0f) | ((truth & 0x0f) << 4));
    else *p = (uint8_t)((*p & 0xf0) | (truth & 0x0f));
}
static uint8_t lut_get(const Fabric *f, unsigned i) {
    uint8_t p = f->lut_packed[i >> 1];
    return (uint8_t)((i & 1) ? (p >> 4) : (p & 0x0f));
}
static unsigned lut2(unsigned a, unsigned b, unsigned truth) {
    return (truth >> ((a << 1) | b)) & 1u;
}
static int add_node(Fabric *f, unsigned a, unsigned b, unsigned truth) {
    if (f->node_count >= MAX_NODES || a >= MAX_WIRES || b >= MAX_WIRES || truth > 15) return -1;
    unsigned i = f->node_count++;
    f->nodes[i].a = (uint16_t)a;
    f->nodes[i].b = (uint16_t)b;
    lut_set(f, i, (uint8_t)truth);
    return (int)(f->input_count + i);
}
static int compile_fabric(const Fabric *f, Compiled *c) {
    unsigned wires = f->input_count + f->node_count;
    if (wires > MAX_WIRES || f->node_count * 2 > MAX_EDGES) return -1;
    memset(c, 0, sizeof(*c));
    uint16_t counts[MAX_WIRES] = {0};
    for (unsigned i = 0; i < f->node_count; ++i) {
        unsigned a=f->nodes[i].a, b=f->nodes[i].b;
        if (a >= wires || b >= wires) return -1;
        counts[a]++;
        if (b != a) counts[b]++;
        c->pending[i] = (uint8_t)(1 + (b != a));
    }
    unsigned total=0;
    for (unsigned w=0; w<wires; ++w) {
        c->fanout_offset[w]=(uint16_t)total;
        total += counts[w];
    }
    c->fanout_offset[wires]=(uint16_t)total;
    if (total > MAX_EDGES) return -1;
    uint16_t cursor[MAX_WIRES];
    memcpy(cursor,c->fanout_offset,wires*sizeof(uint16_t));
    for (unsigned i=0;i<f->node_count;++i) {
        unsigned a=f->nodes[i].a,b=f->nodes[i].b;
        c->fanout_nodes[cursor[a]++]=(uint16_t)i;
        if (b!=a) c->fanout_nodes[cursor[b]++]=(uint16_t)i;
    }
    c->fanout_count=(uint16_t)total;
    return 0;
}
static int evaluate(const Fabric *f, const Compiled *c, const uint8_t *input,
                    uint8_t *output, unsigned *evaluations) {
    uint8_t values[MAX_WIRES]={0}, ready[MAX_WIRES]={0}, queued[MAX_NODES]={0};
    uint16_t queue[MAX_NODES];
    unsigned head=0,tail=0,done=0;
    for(unsigned i=0;i<f->input_count;++i) {
        if(input[i]>1) return -1;
        values[i]=input[i]; ready[i]=1;
    }
    /* Seed events from primary inputs. A node is queued when all unique inputs arrive. */
    for(unsigned i=0;i<f->node_count;++i) {
        unsigned a=f->nodes[i].a,b=f->nodes[i].b;
        unsigned have=(unsigned)ready[a] + (unsigned)(b!=a && ready[b]);
        if(have==c->pending[i]) {
            if(tail>=MAX_NODES) return -3;
            queue[tail++]=(uint16_t)i; queued[i]=1;
        }
    }
    while(head<tail) {
        unsigned n=queue[head++]; queued[n]=0;
        unsigned a=f->nodes[n].a,b=f->nodes[n].b;
        if(!ready[a] || !ready[b]) continue;
        unsigned v=lut2(values[a],values[b],lut_get(f,n));
        unsigned wire=f->input_count+n;
        values[wire]=(uint8_t)v; ready[wire]=1; done++;
        for(unsigned e=c->fanout_offset[wire];e<c->fanout_offset[wire+1];++e) {
            unsigned child=c->fanout_nodes[e];
            if(!queued[child]) {
                unsigned x=f->nodes[child].a,y=f->nodes[child].b;
                if(ready[x] && ready[y]) {
                    if(tail>=MAX_NODES) return -3;
                    queue[tail++]=(uint16_t)child; queued[child]=1;
                }
            }
        }
    }
    if(done != f->node_count) return -2; /* unresolved cycle or malformed graph */
    for(unsigned i=0;i<f->output_count;++i) output[i]=values[f->output_wire[i]];
    if(evaluations) *evaluations=done;
    return 0;
}
static int make_full_adder(Fabric *f) {
    memset(f,0,sizeof(*f)); f->input_count=3;
    int p=add_node(f,0,1,0x6);
    int s=add_node(f,(unsigned)p,2,0x6);
    int g=add_node(f,0,1,0x8);
    int h=add_node(f,(unsigned)p,2,0x8);
    int carry=add_node(f,(unsigned)g,(unsigned)h,0xe);
    if(p<0||s<0||g<0||h<0||carry<0) return -1;
    f->output_count=2; f->output_wire[0]=(uint16_t)s; f->output_wire[1]=(uint16_t)carry;
    return 0;
}
static int make_adder8(Fabric *f) {
    memset(f,0,sizeof(*f)); f->input_count=17;
    unsigned carry=16;
    for(unsigned bit=0;bit<8;++bit) {
        unsigned a=bit,b=8+bit;
        int p=add_node(f,a,b,0x6), s, g, h, co;
        if(p<0) return -1;
        s=add_node(f,(unsigned)p,carry,0x6);
        g=add_node(f,a,b,0x8);
        h=add_node(f,(unsigned)p,carry,0x8);
        if(s<0||g<0||h<0) return -1;
        co=add_node(f,(unsigned)g,(unsigned)h,0xe);
        if(co<0) return -1;
        f->output_wire[bit]=(uint16_t)s;
        carry=(unsigned)co;
    }
    f->output_wire[8]=(uint16_t)carry; f->output_count=9;
    return 0;
}
static unsigned packed_sum(const uint8_t *o) {
    unsigned v=0;
    for(unsigned i=0;i<8;++i) v |= (unsigned)o[i]<<i;
    return v;
}
static int test_all_luts(void) {
    for(unsigned t=0;t<16;++t) for(unsigned a=0;a<2;++a) for(unsigned b=0;b<2;++b)
        if(lut2(a,b,t)!=((t>>((a<<1)|b))&1u)) return 1;
    return 0;
}
static int test_full_adder(void) {
    Fabric f; Compiled c; uint8_t in[3],out[2];
    if(make_full_adder(&f)||compile_fabric(&f,&c)) return 1;
    for(unsigned a=0;a<2;++a)for(unsigned b=0;b<2;++b)for(unsigned ci=0;ci<2;++ci) {
        in[0]=a;in[1]=b;in[2]=ci;
        if(evaluate(&f,&c,in,out,NULL)) return 1;
        unsigned sum=a+b+ci;
        if(out[0]!=(sum&1)||out[1]!=(sum>>1)) return 1;
    }
    return 0;
}
static int test_adder8(void) {
    Fabric f; Compiled c; uint8_t in[17],out[9];
    if(make_adder8(&f)||compile_fabric(&f,&c)) return 1;
    for(unsigned a=0;a<256;++a)for(unsigned b=0;b<256;++b) {
        for(unsigned i=0;i<8;++i) { in[i]=(a>>i)&1; in[8+i]=(b>>i)&1; }
        in[16]=0;
        if(evaluate(&f,&c,in,out,NULL)) return 1;
        if(packed_sum(out)+(out[8]<<8)!=(a+b)) return 1;
    }
    return 0;
}
static int test_reconfiguration(void) {
    Fabric f; Compiled c; uint8_t in[3]={1,1,0},out[2];
    if(make_full_adder(&f)) return 1;
    if(compile_fabric(&f,&c)||evaluate(&f,&c,in,out,NULL)||out[0]!=0) return 1;
    lut_set(&f,0,0xe); /* XOR propagate becomes OR; same evaluator and topology. */
    if(compile_fabric(&f,&c)||evaluate(&f,&c,in,out,NULL)||out[0]!=1) return 1;
    return 0;
}
int main(void) {
    if(test_all_luts()) { puts("FAIL LUT2"); return 1; }
    puts("PASS all 16 LUT2 functions (64 input cases)");
    if(test_full_adder()) { puts("FAIL full adder"); return 1; }
    puts("PASS full adder exhaustive (8 input cases)");
    if(test_adder8()) { puts("FAIL 8-bit adder"); return 1; }
    puts("PASS 8-bit adder exhaustive (65,536 operand pairs)");
    if(test_reconfiguration()) { puts("FAIL reconfiguration"); return 1; }
    puts("PASS LUT reconfiguration on unchanged evaluator");
    Fabric f; Compiled c; uint8_t in[17]={0},out[9]; unsigned evals=0;
    if(make_adder8(&f)||compile_fabric(&f,&c)) return 1;
    in[0]=1; in[8]=1;
    if(evaluate(&f,&c,in,out,&evals)) return 1;
    printf("INFO native nodes=%u packed_LUT_bytes=%u edges=%u evaluations=%u\n",
           f.node_count,(f.node_count+1)/2,c.fanout_count,evals);
    puts("ALL NATIVE FABRIC TESTS PASSED");
    return 0;
}
