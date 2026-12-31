#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WIRES 32
#define CELLS 32
#define REGS 8
#define STEPS 256

typedef struct { unsigned a,b,out; uint8_t lut; } lut2;
typedef struct { unsigned q,d,enable,reset; uint8_t reset_value; } dff;
typedef struct {
  uint8_t wire[WIRES];
  lut2 cells[CELLS]; unsigned nc;
  dff regs[REGS]; unsigned nr;
} netlist;

/* LUT descriptor bit n is the output for input combination n=(b<<1)|a.
   This enumerates all 16 possible two-input Boolean functions. */
static uint8_t lut_eval(uint8_t truth, uint8_t a, uint8_t b) {
  unsigned index = (a & 1u) | ((b & 1u) << 1);
  return (truth >> index) & 1u;
}
static void eval_comb(netlist *n) {
  for (unsigned i=0;i<n->nc;i++) {
    lut2 *c=&n->cells[i];
    n->wire[c->out]=lut_eval(c->lut,n->wire[c->a],n->wire[c->b]);
  }
}
/* All D inputs are evaluated from the old register state; only then commit. */
static void tick(netlist *n, uint8_t reset) {
  uint8_t next[REGS];
  eval_comb(n);
  for (unsigned i=0;i<n->nr;i++) {
    dff *r=&n->regs[i];
    next[i]=reset ? r->reset_value :
      (r->reset ? r->reset_value :
       (r->enable ? n->wire[r->d] : n->wire[r->q]));
  }
  for (unsigned i=0;i<n->nr;i++) n->wire[n->regs[i].q]=next[i];
}
static void add_lut(netlist*n,unsigned a,unsigned b,unsigned out,uint8_t lut) {
  n->cells[n->nc++]=(lut2){a,b,out,(uint8_t)(lut&15u)};
}
static void add_dff(netlist*n,unsigned q,unsigned d,unsigned enable,unsigned reset,uint8_t rv) {
  n->regs[n->nr++]=(dff){q,d,enable,reset,rv};
}
static int test_all_luts(void) {
  for(unsigned lut=0;lut<16;lut++) for(unsigned b=0;b<2;b++) for(unsigned a=0;a<2;a++) {
    unsigned idx=a|(b<<1);
    if(lut_eval((uint8_t)lut,(uint8_t)a,(uint8_t)b)!=((lut>>idx)&1u)) return 0;
  }
  return 1;
}
static int test_counter(void) {
  netlist n={0};
  /* Q0..Q3 are wires 0..3; carry and toggle terms are wires 4..10. */
  add_lut(&n,0,0,4,0x6);       /* NOT Q0: XOR with itself is not needed; LUT 6 is XOR */
  add_lut(&n,0,1,5,0x8);       /* AND */
  add_lut(&n,5,2,6,0x8);       /* carry into bit 2 */
  add_lut(&n,6,3,7,0x8);       /* carry into bit 3 */
  add_lut(&n,1,4,8,0x6);       /* Q1 XOR Q0 */
  add_lut(&n,2,6,9,0x6);       /* Q2 XOR (Q1 AND Q0) */
  add_lut(&n,3,7,10,0x6);      /* Q3 XOR (Q2 AND Q1 AND Q0) */
  add_dff(&n,0,4,1,0,0);
  add_dff(&n,1,8,1,0,0);
  add_dff(&n,2,9,1,0,0);
  add_dff(&n,3,10,1,0,0);
  /* Override Q0 D with constant one through a LUT constant descriptor. */
  n.cells[0].a=0; n.cells[0].b=0; n.cells[0].lut=0xA; /* output equals a */
  /* Use wire 11 as constant one; it is preserved through every tick. */
  n.wire[11]=1;
  n.cells[0]=(lut2){11,11,4,0xF}; /* constant 1 */
  /* Q0 toggles every enabled edge: Q0 XOR 1. */
  n.cells[0]=(lut2){0,11,4,0x6};
  for(unsigned t=0;t<STEPS;t++) {
    tick(&n,0);
    unsigned value=n.wire[0]|(n.wire[1]<<1)|(n.wire[2]<<2)|(n.wire[3]<<3);
    if(value!=((t+1u)&15u)) {
      printf("{""test"":""counter"",""step"":%u,""expected"":%u,""actual"":%u}\n",t+1,(t+1u)&15u,value);
      return 0;
    }
  }
  /* Synchronous reset is applied at the edge, then counting resumes. */
  tick(&n,1);
  if((n.wire[0]|(n.wire[1]<<1)|(n.wire[2]<<2)|(n.wire[3]<<3))!=0) return 0;
  return 1;
}
static int test_enable_hold(void) {
  netlist n={0}; n.wire[0]=1; n.wire[1]=0;
  add_dff(&n,0,1,0,0,0); tick(&n,0);
  return n.wire[0]==1;
}
int main(void) {
  int l=test_all_luts(), c=test_counter(), e=test_enable_hold();
  printf("{""test"":""fp4_clocked_netlist"",""all_16_luts"":%s,""4bit_counter_256_edges"":%s,""clock_enable_hold"":%s,""status"":""%s""}\n",
    l?"true":"false",c?"true":"false",e?"true":"false",(l&&c&&e)?"PASS":"FAIL");
  return (l&&c&&e)?0:1;
}
