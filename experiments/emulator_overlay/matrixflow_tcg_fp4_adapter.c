#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { LANES=64, WORD_BITS=64 };
typedef struct { uint64_t bit[WORD_BITS]; } mf_word64;
typedef enum { MF_MOV,MF_MOVI,MF_AND,MF_OR,MF_XOR,MF_ADD,MF_SUB,MF_SHL,MF_SHR,MF_SAR,MF_EQ,MF_NE,MF_ULT,MF_SLT } mf_opcode;
/* FP4 is a four-bit LUT2 truth-table descriptor, not IEEE floating point. */
static inline uint64_t lut2(uint64_t a,uint64_t b,uint8_t t){
 uint64_t r=0;if(t&1u)r|=~a&~b;if(t&2u)r|=~a&b;if(t&4u)r|=a&~b;if(t&8u)r|=a&b;return r;
}
static inline uint64_t ga(uint64_t a,uint64_t b){return lut2(a,b,0x8);}
static inline uint64_t go(uint64_t a,uint64_t b){return lut2(a,b,0xE);}
static inline uint64_t gx(uint64_t a,uint64_t b){return lut2(a,b,0x6);}
static inline uint64_t gn(uint64_t a){return lut2(a,0,0x3);}
static void pack64(mf_word64*v,const uint64_t in[LANES]){
 memset(v,0,sizeof(*v));for(unsigned l=0;l<LANES;l++){uint64_t m=UINT64_C(1)<<l;for(unsigned b=0;b<64;b++)if((in[l]>>b)&1u)v->bit[b]|=m;}
}
static void unpack64(const mf_word64*v,uint64_t out[LANES]){
 for(unsigned l=0;l<LANES;l++){uint64_t x=0,m=UINT64_C(1)<<l;for(unsigned b=0;b<64;b++)if(v->bit[b]&m)x|=UINT64_C(1)<<b;out[l]=x;}
}
static void addp(const mf_word64*a,const mf_word64*b,uint64_t cin,mf_word64*out,uint64_t*cout){
 uint64_t c=cin;for(unsigned i=0;i<64;i++){uint64_t p=gx(a->bit[i],b->bit[i]),g=ga(a->bit[i],b->bit[i]);out->bit[i]=gx(p,c);c=go(g,ga(p,c));}if(cout)*cout=c;
}
static void eval64(mf_opcode op,const mf_word64*a,const mf_word64*b,unsigned imm,mf_word64*out){
 memset(out,0,sizeof(*out));
 switch(op){
 case MF_MOV:*out=*a;break;
 case MF_MOVI:for(unsigned i=0;i<64;i++)out->bit[i]=(i<32u&&((imm>>i)&1u))?UINT64_MAX:0;break;
 case MF_AND:case MF_OR:case MF_XOR:for(unsigned i=0;i<64;i++)out->bit[i]=op==MF_AND?ga(a->bit[i],b->bit[i]):op==MF_OR?go(a->bit[i],b->bit[i]):gx(a->bit[i],b->bit[i]);break;
 case MF_ADD:addp(a,b,0,out,0);break;
 case MF_SUB:{mf_word64 nb;for(unsigned i=0;i<64;i++)nb.bit[i]=gn(b->bit[i]);addp(a,&nb,UINT64_MAX,out,0);break;}
 case MF_SHL:if(imm<64)for(unsigned i=imm;i<64;i++)out->bit[i]=a->bit[i-imm];break;
 case MF_SHR:if(imm<64)for(unsigned i=0;i+imm<64;i++)out->bit[i]=a->bit[i+imm];break;
 case MF_SAR:if(imm<64)for(unsigned i=0;i<64;i++)out->bit[i]=(i+imm<64)?a->bit[i+imm]:a->bit[63];break;
 case MF_EQ:case MF_NE:{uint64_t d=0;for(unsigned i=0;i<64;i++)d|=gx(a->bit[i],b->bit[i]);out->bit[0]=op==MF_EQ?gn(d):d;break;}
 case MF_ULT:{mf_word64 nb;uint64_t c=0;for(unsigned i=0;i<64;i++)nb.bit[i]=gn(b->bit[i]);addp(a,&nb,UINT64_MAX,out,&c);memset(out,0,sizeof(*out));out->bit[0]=gn(c);break;}
 case MF_SLT:{mf_word64 nb,d;for(unsigned i=0;i<64;i++)nb.bit[i]=gn(b->bit[i]);addp(a,&nb,UINT64_MAX,&d,0);uint64_t sd=gx(a->bit[63],b->bit[63]);out->bit[0]=go(ga(sd,a->bit[63]),ga(gn(sd),d.bit[63]));break;}
 }
}
#ifndef MATRIXFLOW_FP4_ADAPTER_LIBRARY
static uint64_t scalar(mf_opcode op,uint64_t a,uint64_t b,unsigned imm){
 switch(op){
 case MF_MOV:return a;case MF_MOVI:return(uint64_t)imm;case MF_AND:return a&b;case MF_OR:return a|b;case MF_XOR:return a^b;
 case MF_ADD:return a+b;case MF_SUB:return a-b;case MF_SHL:return imm<64?a<<imm:0;case MF_SHR:return imm<64?a>>imm:0;
 case MF_SAR:return imm<64?(uint64_t)((int64_t)a>>imm):(uint64_t)((int64_t)a>>63);
 case MF_EQ:return a==b;case MF_NE:return a!=b;case MF_ULT:return a<b;case MF_SLT:return(int64_t)a<(int64_t)b;
 }return 0;
}
static uint64_t rng(uint64_t*s){uint64_t x=*s;x^=x>>12;x^=x<<25;x^=x>>27;*s=x;return x*UINT64_C(2685821657736338717);}
static int check_luts(void){
 for(unsigned t=0;t<16;t++)for(unsigned a=0;a<2;a++)for(unsigned b=0;b<2;b++){
  uint64_t got=lut2(a?UINT64_MAX:0,b?UINT64_MAX:0,(uint8_t)t)&1u,want=(t>>((a<<1)|b))&1u;if(got!=want)return 0;
 }return 1;
}
static int check_ops(unsigned iterations){
 static const mf_opcode ops[]={MF_MOV,MF_MOVI,MF_AND,MF_OR,MF_XOR,MF_ADD,MF_SUB,MF_SHL,MF_SHR,MF_SAR,MF_EQ,MF_NE,MF_ULT,MF_SLT};
 uint64_t a[64],b[64],got[64],s=UINT64_C(0x8d12e5a4c39b760f);mf_word64 pa,pb,po;unsigned cases=0;
 for(unsigned it=0;it<iterations;it++){
  for(unsigned l=0;l<64;l++){a[l]=rng(&s);b[l]=rng(&s);}pack64(&pa,a);pack64(&pb,b);
  for(unsigned oi=0;oi<14;oi++){unsigned imm=(unsigned)(rng(&s)&63u);eval64(ops[oi],&pa,&pb,imm,&po);unpack64(&po,got);
   for(unsigned l=0;l<64;l++){uint64_t want=scalar(ops[oi],a[l],b[l],imm);if(got[l]!=want){fprintf(stderr,"FAIL op=%u iter=%u lane=%u imm=%u got=%016" PRIx64 " want=%016" PRIx64 "\n",(unsigned)ops[oi],it,l,imm,got[l],want);return 0;}cases++;}
  }
 }
 printf("{\"type\":\"correctness\",\"test\":\"fp4_lut2_and_tcg_subset_differential\",\"operations\":14,\"iterations\":%u,\"lane_cases\":%u,\"status\":\"PASS\"}\n",iterations,cases);return 1;
}
int main(int argc,char**argv){
 unsigned iterations=1000;if(argc==3&&!strcmp(argv[1],"--iterations"))iterations=(unsigned)strtoul(argv[2],0,10);else if(argc!=1)return 2;if(iterations<1||iterations>100000)return 2;
 puts("{\"type\":\"header\",\"schema\":\"matrixflow-tcg-fp4-adapter-prototype-v1\",\"guest_word_bits\":64,\"bit_sliced_lanes\":64,\"fp4_encoding\":\"4-bit LUT2 truth table; index=(A<<1)|B\",\"operations\":\"MOV,MOVI,AND,OR,XOR,ADD,SUB,SHL,SHR,SAR,EQ,NE,ULT,SLT\",\"execution\":\"host CPU software bit-slicing; not physical reconfigurable logic\"}");
 if(!check_luts()){fputs("LUT2 validation failed\n",stderr);return 1;}puts("{\"type\":\"correctness\",\"test\":\"all_16_LUT2_truth_tables\",\"status\":\"PASS\"}");return check_ops(iterations)?0:1;
}

#endif /* MATRIXFLOW_FP4_ADAPTER_LIBRARY */
