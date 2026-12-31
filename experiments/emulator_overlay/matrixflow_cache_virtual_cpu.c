#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define REGS 8
#define BITS 64
static volatile uint64_t sink;
static double now_s(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (double)t.tv_sec+(double)t.tv_nsec*1e-9;}
static uint64_t rng(uint64_t *s){*s^=*s<<13;*s^=*s>>7;*s^=*s<<17;return *s;}
static uint64_t hash_word(uint64_t h,uint64_t x){h^=x+UINT64_C(0x9e3779b97f4a7c15)+(h<<6)+(h>>2);return h;}

/* One bit in each plane represents one independent virtual CPU context.
   A 64-context group therefore executes Boolean logic across 64 VCPUs
   using one host uint64_t operation per guest bit position. */
typedef struct { uint64_t p[REGS][BITS]; } mf_group;
typedef struct { uint64_t r[REGS]; } scalar_cpu;

static void bs_add(const uint64_t *a,const uint64_t *b,uint64_t *o){
 uint64_t carry=0;
 for(unsigned bit=0;bit<64;bit++){uint64_t x=a[bit]^b[bit],g=a[bit]&b[bit];o[bit]=x^carry;carry=g|(x&carry);}
}
static void bs_xor(const uint64_t*a,const uint64_t*b,uint64_t*o){for(unsigned i=0;i<64;i++)o[i]=a[i]^b[i];}
static void bs_and(const uint64_t*a,const uint64_t*b,uint64_t*o){for(unsigned i=0;i<64;i++)o[i]=a[i]&b[i];}
static void bs_program(mf_group*g){
 uint64_t tmp[BITS];
 bs_add(g->p[0],g->p[1],tmp); for(unsigned b=0;b<64;b++)g->p[2][b]=tmp[b];
 bs_xor(g->p[2],g->p[3],g->p[4]);
 bs_add(g->p[4],g->p[1],tmp); for(unsigned b=0;b<64;b++)g->p[5][b]=tmp[b];
 bs_and(g->p[5],g->p[2],g->p[6]);
 bs_xor(g->p[6],g->p[0],g->p[7]);
 bs_add(g->p[7],g->p[4],tmp); for(unsigned b=0;b<64;b++)g->p[0][b]=tmp[b];
}
static void scalar_program(scalar_cpu*c){
 c->r[2]=c->r[0]+c->r[1];c->r[4]=c->r[2]^c->r[3];
 c->r[5]=c->r[4]+c->r[1];c->r[6]=c->r[5]&c->r[2];
 c->r[7]=c->r[6]^c->r[0];c->r[0]=c->r[7]+c->r[4];
}
static uint64_t scalar_hash(const scalar_cpu*c,size_t n){uint64_t h=UINT64_C(0xcbf29ce484222325);for(size_t i=0;i<n;i++)for(unsigned r=0;r<REGS;r++)h=hash_word(h,c[i].r[r]);return h;}
static uint64_t bs_hash(const mf_group*g,size_t groups,size_t n){
 uint64_t h=UINT64_C(0xcbf29ce484222325);
 for(size_t lane=0;lane<n;lane++)for(unsigned r=0;r<REGS;r++){uint64_t v=0;size_t group=lane/64,bit=lane%64;for(unsigned b=0;b<64;b++)v|=((g[group].p[r][b]>>bit)&1u)<<b;h=hash_word(h,v);}
 return h;
}
static int run(size_t n,unsigned rounds){
 size_t groups=(n+63)/64;mf_group *g=calloc(groups,sizeof(*g));scalar_cpu*s=calloc(n,sizeof(*s));if(!g||!s)return 0;
 uint64_t seed=UINT64_C(0x4d61747269784650);
 for(size_t lane=0;lane<n;lane++)for(unsigned r=0;r<REGS;r++){uint64_t v=rng(&seed);s[lane].r[r]=v;size_t q=lane/64,k=lane%64;for(unsigned b=0;b<64;b++)if((v>>b)&1u)g[q].p[r][b]|=UINT64_C(1)<<k;}
 double a=now_s();for(unsigned r=0;r<rounds;r++)for(size_t q=0;q<groups;q++)bs_program(&g[q]);double b=now_s();
 double c=now_s();for(unsigned r=0;r<rounds;r++)for(size_t i=0;i<n;i++)scalar_program(&s[i]);double d=now_s();
 uint64_t hb=bs_hash(g,groups,n),hs=scalar_hash(s,n);sink^=hb^hs;
 double bt=b-a,st=d-c;int ok=hb==hs;
 printf("{\"contexts\":%zu,\"groups64\":%zu,\"working_set_bytes\":%zu,\"rounds\":%u,\"matrixflow_s\":%.6f,\"scalar_s\":%.6f,\"matrixflow_context_updates_s\":%.0f,\"scalar_context_updates_s\":%.0f,\"speedup\":%.3f,\"checksum_match\":%s,\"checksum\":\"%016" PRIx64 "\"}\n",n,groups,groups*sizeof(*g),rounds,bt,st,(double)n*rounds/bt,(double)n*rounds/st,st/bt,ok?"true":"false",hb);
 free(g);free(s);return ok;
}
int main(void){
 puts("{\"test\":\"cache-resident-virtual-cpu\",\"description\":\"64 logical CPU contexts share bit-plane operations; compare against scalar software VCPUs. Host CPU still executes all work.\"}");
 const size_t sizes[]={64,256,1024,4096};const unsigned rounds[]={30000,12000,4000,1000};
 for(unsigned i=0;i<4;i++)if(!run(sizes[i],rounds[i])){fputs("CHECKSUM MISMATCH\n",stderr);return 1;}
 puts("{\"status\":\"PASS\",\"meaning\":\"Exact equivalence demonstrated; performance must be judged from measured speedup, not virtual context count.\"}");return 0;
}
