#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_SITES 4096
#define LANES 64
#define CYCLES 80
typedef struct { unsigned ndim; size_t dim[6], stride[6], sites; } lattice;
static double now_s(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (double)t.tv_sec+(double)t.tv_nsec*1e-9;}
static uint64_t rng(uint64_t *s){*s^=*s<<13;*s^=*s>>7;*s^=*s<<17;return *s;}
static size_t neighbour(const lattice*l,size_t i,unsigned axis){size_t c=(i/l->stride[axis])%l->dim[axis];return c+1==l->dim[axis]?i-(l->dim[axis]-1)*l->stride[axis]:i+l->stride[axis];}
static int enabled(unsigned domain,unsigned cycle){return domain==0u || (cycle%2u)==0u;}
static void packed_tick(const lattice*l,uint64_t *q,uint64_t *pipe,unsigned cycle){
 uint64_t *nq=malloc(l->sites*sizeof(*nq)),*np=malloc(l->sites*sizeof(*np));if(!nq||!np)exit(2);
 for(size_t i=0;i<l->sites;i++){
  size_t a=neighbour(l,i,0),b=neighbour(l,i,l->ndim-1),m=neighbour(l,i,l->ndim/2);
  uint64_t d=(q[i]&q[a])^(q[b]|pipe[i]);uint64_t pd=q[i]^q[m];
  nq[i]=q[i];np[i]=pipe[i];
  if(enabled((unsigned)(i&1u),cycle)){nq[i]=d;np[i]=pd;}
 }
 memcpy(q,nq,l->sites*sizeof(*q));memcpy(pipe,np,l->sites*sizeof(*pipe));free(nq);free(np);
}
static void scalar_tick(const lattice*l,uint8_t *q,uint8_t *pipe,unsigned cycle){
 uint8_t *nq=malloc(l->sites*LANES),*np=malloc(l->sites*LANES);if(!nq||!np)exit(2);
 for(size_t i=0;i<l->sites;i++){
  size_t a=neighbour(l,i,0),b=neighbour(l,i,l->ndim-1),m=neighbour(l,i,l->ndim/2);
  for(unsigned k=0;k<LANES;k++){
   uint8_t d=(uint8_t)((q[i*LANES+k]&q[a*LANES+k])^(q[b*LANES+k]|pipe[i*LANES+k]));
   uint8_t pd=(uint8_t)(q[i*LANES+k]^q[m*LANES+k]);
   nq[i*LANES+k]=q[i*LANES+k];np[i*LANES+k]=pipe[i*LANES+k];
   if(enabled((unsigned)(i&1u),cycle)){nq[i*LANES+k]=d;np[i*LANES+k]=pd;}
  }
 }
 memcpy(q,nq,l->sites*LANES);memcpy(pipe,np,l->sites*LANES);free(nq);free(np);
}
static uint64_t checksum_packed(const uint64_t*q,const uint64_t*p,size_t n){uint64_t h=UINT64_C(0xcbf29ce484222325);for(size_t i=0;i<n;i++){h^=q[i];h*=UINT64_C(0x100000001b3);h^=p[i];h*=UINT64_C(0x100000001b3);}return h;}
static uint64_t checksum_scalar(const uint8_t*q,const uint8_t*p,size_t n){uint64_t h=UINT64_C(0xcbf29ce484222325);for(size_t i=0;i<n;i++){uint64_t qv=0,pv=0;for(unsigned k=0;k<LANES;k++){if(q[i*LANES+k])qv|=UINT64_C(1)<<k;if(p[i*LANES+k])pv|=UINT64_C(1)<<k;}h^=qv;h*=UINT64_C(0x100000001b3);h^=pv;h*=UINT64_C(0x100000001b3);}return h;}
static int run(unsigned ndim,const size_t*dims){
 lattice l={0};l.ndim=ndim;l.sites=1;for(unsigned a=0;a<ndim;a++){l.dim[a]=dims[a];l.stride[a]=l.sites;l.sites*=dims[a];}
 if(l.sites>MAX_SITES)return 0;
 uint64_t *q=calloc(l.sites,sizeof(*q)),*p=calloc(l.sites,sizeof(*p)),seed=UINT64_C(0x4d465f434c4f434b);
 uint8_t *sq=calloc(l.sites*LANES,1),*sp=calloc(l.sites*LANES,1);if(!q||!p||!sq||!sp)return 0;
 for(size_t i=0;i<l.sites;i++)for(unsigned k=0;k<LANES;k++){unsigned x=(unsigned)(rng(&seed)&1u),y=(unsigned)(rng(&seed)&1u);sq[i*LANES+k]=(uint8_t)x;sp[i*LANES+k]=(uint8_t)y;if(x)q[i]|=UINT64_C(1)<<k;if(y)p[i]|=UINT64_C(1)<<k;}
 double a=now_s();for(unsigned c=0;c<CYCLES;c++)packed_tick(&l,q,p,c);double b=now_s();
 double c=now_s();for(unsigned t=0;t<CYCLES;t++)scalar_tick(&l,sq,sp,t);double d=now_s();
 uint64_t hp=checksum_packed(q,p,l.sites),hs=checksum_scalar(sq,sp,l.sites);int ok=hp==hs;
 printf("{\"dimensions\":%u,\"shape\":[",ndim);for(unsigned x=0;x<ndim;x++)printf("%s%zu",x?",":"",dims[x]);
 printf("],\"sites\":%zu,\"parallel_lanes_per_site\":%u,\"logical_state_bits\":%zu,\"cycles\":%u,\"packed_seconds\":%.6f,\"scalar_seconds\":%.6f,\"packed_over_scalar\":%.3f,\"packed_checksum\":\"%016" PRIx64 "\",\"scalar_checksum\":\"%016" PRIx64 "\",\"exact_match\":%s}\n",l.sites,LANES,l.sites*LANES*2,CYCLES,b-a,d-c,(d-c)/(b-a),hp,hs,ok?"true":"false");
 free(q);free(p);free(sq);free(sp);return ok;
}
int main(void){
 const size_t d1[]={4096},d2[]={64,64},d3[]={16,16,16},d6[]={4,4,4,4,4,4};
 puts("{\"test\":\"matrixflow_clocked_multidimensional_fabric\",\"clock_model\":\"deterministic logical rising-edge scheduler; clock enable domains update on selected edges\",\"physical_clock_claim\":false}");
 if(!run(1,d1)||!run(2,d2)||!run(3,d3)||!run(6,d6)){puts("{\"status\":\"FAIL\"}");return 1;}
 puts("{\"status\":\"PASS\",\"meaning\":\"Packed 64-lane clocked lattice exactly matches scalar reference across 1D, 2D, 3D and 6D layouts.\"}");return 0;
}
