#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <inttypes.h>
#define REPEATS 3
static double now_s(void){struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return (double)t.tv_sec+(double)t.tv_nsec/1e9;}
static uint32_t rng=0x4d46504fu;
static uint32_t rnd(void){rng^=rng<<13; rng^=rng>>17; rng^=rng<<5; return rng;}
static void scalar(const int8_t*A,const int8_t*B,int32_t*C,int n){memset(C,0,(size_t)n*n*sizeof(*C));for(int i=0;i<n;i++)for(int k=0;k<n;k++){int32_t a=A[(size_t)i*n+k];for(int j=0;j<n;j++)C[(size_t)i*n+j]+=a*B[(size_t)k*n+j];}}
static void blocked(const int8_t*A,const int8_t*B,int32_t*C,int n){memset(C,0,(size_t)n*n*sizeof(*C));const int t=32;for(int ii=0;ii<n;ii+=t)for(int kk=0;kk<n;kk+=t)for(int jj=0;jj<n;jj+=t)for(int i=ii;i<n&&i<ii+t;i++)for(int k=kk;k<n&&k<kk+t;k++){int32_t a=A[(size_t)i*n+k];for(int j=jj;j<n&&j<jj+t;j++)C[(size_t)i*n+j]+=a*B[(size_t)k*n+j];}}
/* Coarse-grained 4x4 PE: each PE owns one output accumulator. */
static void bigpe4(const int8_t*A,const int8_t*B,int32_t*C,int n){memset(C,0,(size_t)n*n*sizeof(*C));for(int ii=0;ii<n;ii+=4)for(int jj=0;jj<n;jj+=4){int32_t acc[4][4]={{0}};for(int k=0;k<n;k++)for(int r=0;r<4&&ii+r<n;r++){int32_t a=A[(size_t)(ii+r)*n+k];for(int q=0;q<4&&jj+q<n;q++)acc[r][q]+=a*B[(size_t)k*n+jj+q];}for(int r=0;r<4&&ii+r<n;r++)for(int q=0;q<4&&jj+q<n;q++)C[(size_t)(ii+r)*n+jj+q]=acc[r][q];}}
/* Software dataflow model: K advances while each PE in an 8x8 tile retains its accumulator. */
static void systolic8(const int8_t*A,const int8_t*B,int32_t*C,int n){memset(C,0,(size_t)n*n*sizeof(*C));for(int ii=0;ii<n;ii+=8)for(int jj=0;jj<n;jj+=8){int32_t pe[8][8]={{0}};for(int k=0;k<n;k++){int8_t av[8],bv[8];for(int r=0;r<8;r++)av[r]=(ii+r<n)?A[(size_t)(ii+r)*n+k]:0;for(int q=0;q<8;q++)bv[q]=(jj+q<n)?B[(size_t)k*n+jj+q]:0;for(int r=0;r<8;r++)for(int q=0;q<8;q++)pe[r][q]+=(int32_t)av[r]*bv[q];}for(int r=0;r<8&&ii+r<n;r++)for(int q=0;q<8&&jj+q<n;q++)C[(size_t)(ii+r)*n+jj+q]=pe[r][q];}}
static uint64_t checksum(const int32_t*x,size_t n){uint64_t h=1469598103934665603ULL;for(size_t i=0;i<n;i++){h^=(uint32_t)x[i];h*=1099511628211ULL;}return h;}
typedef void(*kernel)(const int8_t*,const int8_t*,int32_t*,int);
static const char*names[]={"scalar_ikj","cache_blocked_32","big_pe_4x4","systolic_tile_8x8"};
static kernel kernels[]={scalar,blocked,bigpe4,systolic8};
int main(void){const int sizes[]={64,128,256,512};printf("{\"schema\":\"matrixflow-ai-fabric-gemm-v1\",\"arithmetic\":\"signed_int8_x_int8_accumulate_int32\",\"repeats\":%d,\"methods\":[",REPEATS);for(int s=0;s<4;s++){int n=sizes[s];size_t nn=(size_t)n*n;int8_t*A=malloc(nn),*B=malloc(nn);int32_t*ref=malloc(nn*sizeof(*ref)),*out=malloc(nn*sizeof(*out));if(!A||!B||!ref||!out)return 2;for(size_t i=0;i<nn;i++){A[i]=(int8_t)((int)(rnd()%32)-16);B[i]=(int8_t)((int)(rnd()%32)-16);}scalar(A,B,ref,n);uint64_t expected=checksum(ref,nn);if(s)printf(",");printf("{\"n\":%d,\"working_set_bytes\":%zu,\"results\":[",n,nn*(sizeof(*A)+sizeof(*B)+sizeof(*ref)));for(int m=0;m<4;m++){double times[REPEATS];uint64_t got=0;for(int r=0;r<REPEATS;r++){double t=now_s();kernels[m](A,B,out,n);times[r]=(now_s()-t)*1000.0;got=checksum(out,nn);}if(got!=expected){fprintf(stderr,"correctness failure n=%d method=%s\n",n,names[m]);return 3;}for(int a=0;a<REPEATS;a++)for(int b=a+1;b<REPEATS;b++)if(times[b]<times[a]){double z=times[a];times[a]=times[b];times[b]=z;}double ms=times[1],gflops=(2.0*n*n*n)/(ms*1e6);if(m)printf(",");printf("{\"name\":\"%s\",\"median_ms\":%.6f,\"gflops\":%.6f,\"checksum\":\"%016" PRIx64 "\"}",names[m],ms,gflops,got);}printf("]}");free(A);free(B);free(ref);free(out);}printf("]}\n");return 0;}
