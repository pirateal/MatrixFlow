#define _POSIX_C_SOURCE 200809L
#include "matrixflow_fp4_kernels.h"
#include <immintrin.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define N (256u * 1024u)
#define SAMPLES 9
#define TARGET_SECONDS 0.100
typedef void (*fused_fn)(const uint8_t*,const uint8_t*,const uint8_t*,const uint8_t*,uint8_t*,size_t);
static double now(clockid_t id){struct timespec t;clock_gettime(id,&t);return (double)t.tv_sec+(double)t.tv_nsec/1e9;}
static uint64_t hash_bytes(const uint8_t*p,size_t n){uint64_t h=1469598103934665603ULL;for(size_t i=0;i<n;i++){h^=p[i];h*=1099511628211ULL;}return h;}
static void fused_scalar(const uint8_t*a,const uint8_t*b,const uint8_t*c,const uint8_t*d,uint8_t*o,size_t n){for(size_t i=0;i<n;i++){unsigned lo=((a[i]&15u)+(b[i]&15u)+(c[i]&15u)+(d[i]&15u))&15u;unsigned hi=((a[i]>>4)+(b[i]>>4)+(c[i]>>4)+(d[i]>>4))&15u;o[i]=(uint8_t)((hi<<4)|lo);}}
#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2"))) static void fused_avx2(const uint8_t*a,const uint8_t*b,const uint8_t*c,const uint8_t*d,uint8_t*o,size_t n){
 size_t i=0;const __m256i m=_mm256_set1_epi8(15),hm=_mm256_set1_epi8((char)0xf0);
 for(;i+32<=n;i+=32){__m256i x=_mm256_loadu_si256((const __m256i*)(a+i)),y=_mm256_loadu_si256((const __m256i*)(b+i)),z=_mm256_loadu_si256((const __m256i*)(c+i)),w=_mm256_loadu_si256((const __m256i*)(d+i));
 __m256i lo=_mm256_add_epi8(_mm256_add_epi8(_mm256_and_si256(x,m),_mm256_and_si256(y,m)),_mm256_add_epi8(_mm256_and_si256(z,m),_mm256_and_si256(w,m)));
 __m256i hi=_mm256_add_epi8(_mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(x,4),m),_mm256_and_si256(_mm256_srli_epi16(y,4),m)),_mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(z,4),m),_mm256_and_si256(_mm256_srli_epi16(w,4),m)));
 _mm256_storeu_si256((__m256i*)(o+i),_mm256_or_si256(_mm256_and_si256(lo,m),_mm256_and_si256(_mm256_slli_epi16(hi,4),hm)));}fused_scalar(a+i,b+i,c+i,d+i,o+i,n-i);}
__attribute__((target("avx512f,avx512bw"))) static void fused_avx512(const uint8_t*a,const uint8_t*b,const uint8_t*c,const uint8_t*d,uint8_t*o,size_t n){
 size_t i=0;const __m512i m=_mm512_set1_epi8(15),hm=_mm512_set1_epi8((char)0xf0);
 for(;i+64<=n;i+=64){__m512i x=_mm512_loadu_si512(a+i),y=_mm512_loadu_si512(b+i),z=_mm512_loadu_si512(c+i),w=_mm512_loadu_si512(d+i);
 __m512i lo=_mm512_add_epi8(_mm512_add_epi8(_mm512_and_si512(x,m),_mm512_and_si512(y,m)),_mm512_add_epi8(_mm512_and_si512(z,m),_mm512_and_si512(w,m)));
 __m512i hi=_mm512_add_epi8(_mm512_add_epi8(_mm512_and_si512(_mm512_srli_epi16(x,4),m),_mm512_and_si512(_mm512_srli_epi16(y,4),m)),_mm512_add_epi8(_mm512_and_si512(_mm512_srli_epi16(z,4),m),_mm512_and_si512(_mm512_srli_epi16(w,4),m)));
 _mm512_storeu_si512(o+i,_mm512_or_si512(_mm512_and_si512(lo,m),_mm512_and_si512(_mm512_slli_epi16(hi,4),hm)));}fused_scalar(a+i,b+i,c+i,d+i,o+i,n-i);}
#endif
static void unfused(const uint8_t*a,const uint8_t*b,const uint8_t*c,const uint8_t*d,uint8_t*o,uint8_t*t1,uint8_t*t2,uint8_t*f,size_t n,mf_fp4_backend be){be.add_independent_lanes(a,b,t1,f,n);be.add_independent_lanes(t1,c,t2,f,n);be.add_independent_lanes(t2,d,o,f,n);}
static void run_case(const char*name,fused_fn fn,const uint8_t*a,const uint8_t*b,const uint8_t*c,const uint8_t*d,uint8_t*out,size_t n){
 double s[SAMPLES],cpu_total=0,wall_total=0;uint64_t bytes=0;volatile uint64_t sink=0;fn(a,b,c,d,out,n);
 for(int k=0;k<SAMPLES;k++){double w0=now(CLOCK_MONOTONIC),c0=now(CLOCK_PROCESS_CPUTIME_ID);uint64_t passes=0;do{fn(a,b,c,d,out,n);passes++;}while(now(CLOCK_MONOTONIC)-w0<TARGET_SECONDS);double wall=now(CLOCK_MONOTONIC)-w0,cpu=now(CLOCK_PROCESS_CPUTIME_ID)-c0;s[k]=wall;wall_total+=wall;cpu_total+=cpu;bytes+=(uint64_t)n*passes;sink^=hash_bytes(out,n)+(uint64_t)k;printf("{\"case\":\"%s\",\"sample\":%d,\"passes\":%llu,\"wall_s\":%.6f,\"cpu_s\":%.6f}\n",name,k+1,(unsigned long long)passes,wall,cpu);}
 for(int i=0;i<SAMPLES;i++)for(int j=i+1;j<SAMPLES;j++)if(s[j]<s[i]){double t=s[i];s[i]=s[j];s[j]=t;}
 printf("{\"summary\":\"%s\",\"median_s\":%.6f,\"min_s\":%.6f,\"max_s\":%.6f,\"logical_output_GB_s\":%.4f,\"cpu_wall_ratio\":%.4f,\"checksum\":\"%016llx\"}\n",name,s[4],s[0],s[8],(double)bytes/wall_total/1e9,cpu_total/wall_total,(unsigned long long)sink);}
int main(void){
 uint8_t*a=aligned_alloc(64,N),*b=aligned_alloc(64,N),*c=aligned_alloc(64,N),*d=aligned_alloc(64,N),*ref=aligned_alloc(64,N),*out=aligned_alloc(64,N),*t1=aligned_alloc(64,N),*t2=aligned_alloc(64,N),*f=aligned_alloc(64,N);
 if(!a||!b||!c||!d||!ref||!out||!t1||!t2||!f){return 2;}
 uint32_t x=0x9e3779b9u;
 for(size_t i=0;i<N;i++){x^=x<<13;x^=x>>17;x^=x<<5;a[i]=(uint8_t)x;x^=x<<13;x^=x>>17;x^=x<<5;b[i]=(uint8_t)x;x^=x<<13;x^=x>>17;x^=x<<5;c[i]=(uint8_t)x;x^=x<<13;x^=x>>17;x^=x<<5;d[i]=(uint8_t)x;}
 fused_scalar(a,b,c,d,ref,N);mf_fp4_backend be=mf_fp4_choose_backend();fused_fn selected=fused_scalar;const char*name="scalar";
#if defined(__x86_64__) || defined(__i386__)
 if(!strcmp(be.name,"avx2")){selected=fused_avx2;name="avx2";}if(!strcmp(be.name,"avx512")){selected=fused_avx512;name="avx512";}
#endif
 selected(a,b,c,d,out,N);if(memcmp(ref,out,N)){fprintf(stderr,"fused SIMD mismatch\n");return 3;}unfused(a,b,c,d,out,t1,t2,f,N,be);if(memcmp(ref,out,N)){fprintf(stderr,"unfused mismatch\n");return 4;}
 printf("{\"schema\":\"matrixflow-fp4-fused-pipeline-v1\",\"bytes_per_input\":%u,\"working_set_bytes\":%u,\"samples\":%d,\"target_sample_s\":%.3f,\"backend\":\"%s\",\"correctness\":\"PASS\"}\n",N,N*9,SAMPLES,TARGET_SECONDS,name);
 run_case("fused_scalar",fused_scalar,a,b,c,d,out,N);run_case(name,selected,a,b,c,d,out,N);
 double w0=now(CLOCK_MONOTONIC),c0=now(CLOCK_PROCESS_CPUTIME_ID);uint64_t passes=0;do{unfused(a,b,c,d,out,t1,t2,f,N,be);passes++;}while(now(CLOCK_MONOTONIC)-w0<TARGET_SECONDS*SAMPLES);double wall=now(CLOCK_MONOTONIC)-w0,cpu=now(CLOCK_PROCESS_CPUTIME_ID)-c0;
 printf("{\"summary\":\"unfused_%s\",\"passes\":%llu,\"wall_s\":%.6f,\"cpu_s\":%.6f,\"logical_output_GB_s\":%.4f,\"cpu_wall_ratio\":%.4f,\"checksum\":\"%016llx\"}\n",be.name,(unsigned long long)passes,wall,cpu,(double)N*passes/wall/1e9,cpu/wall,(unsigned long long)hash_bytes(out,N));
 free(a);free(b);free(c);free(d);free(ref);free(out);free(t1);free(t2);free(f);return 0;}
