#include <stdint.h>
#include <stdio.h>
#define WIRES 32
#define CELLS 32
#define REGS 8
#define STEPS 256

typedef struct { unsigned a,b,out; uint8_t lut; } lut2;
typedef struct { unsigned q,d,enable; uint8_t reset_value; } dff;
typedef struct { uint8_t wire[WIRES]; lut2 cells[CELLS]; unsigned nc; dff regs[REGS]; unsigned nr; } netlist;

/* Truth-table bit index = a + 2*b; all 16 two-input Boolean functions fit in FP4. */
static uint8_t lut_eval(uint8_t truth,uint8_t a,uint8_t b) {
  return (truth >> ((a&1u)|((b&1u)<<1))) & 1u;
}
static void add_lut(netlist*n,unsigned a,unsigned b,unsigned out,uint8_t lut) {
  n->cells[n->nc++]=(lut2){a,b,out,(uint8_t)(lut&15u)};
}
static void add_dff(netlist*n,unsigned q,unsigned d,unsigned enable,uint8_t reset_value) {
  n->regs[n->nr++]=(dff){q,d,enable,reset_value};
}
static void tick(netlist*n,uint8_t reset) {
  uint8_t next[REGS];
  for(unsigned i=0;i<n->nc;i++) {
    lut2*c=&n->cells[i];
    n->wire[c->out]=lut_eval(c->lut,n->wire[c->a],n->wire[c->b]);
  }
  /* Snapshot all next-state values before committing any register. */
  for(unsigned i=0;i<n->nr;i++) {
    dff*r=&n->regs[i];
    next[i]=reset?r->reset_value:(r->enable?n->wire[r->d]:n->wire[r->q]);
  }
  for(unsigned i=0;i<n->nr;i++) n->wire[n->regs[i].q]=next[i];
}
static int test_lut_truth_tables(void) {
  for(unsigned lut=0;lut<16;lut++) for(unsigned b=0;b<2;b++) for(unsigned a=0;a<2;a++)
    if(lut_eval((uint8_t)lut,(uint8_t)a,(uint8_t)b)!=((lut>>(a|(b<<1)))&1u)) return 0;
  return 1;
}
static int test_counter(void) {
  netlist n={0};
  n.wire[11]=1; /* constant-one input */
  add_lut(&n,0,11,4,0x6);  /* D0 = Q0 XOR 1 */
  add_lut(&n,0,1,5,0x8);   /* carry1 = Q0 AND Q1 */
  add_lut(&n,5,2,6,0x8);   /* carry2 = carry1 AND Q2 */
  add_lut(&n,6,3,7,0x8);   /* carry3 = carry2 AND Q3 */
  add_lut(&n,1,0,8,0x6);   /* D1 = Q1 XOR Q0 */
  add_lut(&n,2,5,9,0x6);   /* D2 = Q2 XOR carry1 */
  add_lut(&n,3,6,10,0x6);  /* D3 = Q3 XOR carry2 */
  add_dff(&n,0,4,1,0); add_dff(&n,1,8,1,0);
  add_dff(&n,2,9,1,0); add_dff(&n,3,10,1,0);
  for(unsigned t=0;t<STEPS;t++) {
    tick(&n,0);
    unsigned value=n.wire[0]|(n.wire[1]<<1)|(n.wire[2]<<2)|(n.wire[3]<<3);
    if(value!=((t+1u)&15u)) {
      printf("{\"test\":\"counter\",\"edge\":%u,\"expected\":%u,\"actual\":%u}\n",t+1,(t+1u)&15u,value);
      return 0;
    }
  }
  tick(&n,1); /* synchronous reset */
  return (n.wire[0]|(n.wire[1]<<1)|(n.wire[2]<<2)|(n.wire[3]<<3))==0;
}
static int test_clock_enable_hold(void) {
  netlist n={0}; n.wire[0]=1; n.wire[1]=0;
  add_dff(&n,0,1,0,0); tick(&n,0);
  return n.wire[0]==1;
}
int main(void) {
  int l=test_lut_truth_tables(),c=test_counter(),e=test_clock_enable_hold();
  printf("{\"test\":\"fp4_clocked_netlist\",\"all_16_luts\":%s,\"4bit_counter_256_edges_and_sync_reset\":%s,\"clock_enable_hold\":%s,\"status\":\"%s\"}\n",
    l?"true":"false",c?"true":"false",e?"true":"false",(l&&c&&e)?"PASS":"FAIL");
  return (l&&c&&e)?0:1;
}
