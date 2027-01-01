#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#define QK 32
#define REPEATS 9
/* GGML adapter uses upstream block definitions from quants.h; local layouts are ABI-checked above. */
#ifdef MATRIXFLOW_WITH_GGML
#include "quants.h"
#include "ggml-quants.h"
#else
typedef struct { uint16_t d; uint8_t qs[16]; } block_q4_0;
typedef struct { uint16_t d; int8_t qs[32]; } block_q8_0;
#endif
_Static_assert(sizeof(block_q4_0) == 18, "GGML Q4_0 block layout must be 18 bytes");
_Static_assert(sizeof(block_q8_0) == 34, "GGML Q8_0 block layout must be 34 bytes");
#ifdef MATRIXFLOW_WITH_GGML
static float dot_ggml_dequant_reference(const void *a, const void *b, int nb) {
 const int64_t n = (int64_t)nb * QK;
 float *qa = malloc((size_t)n * sizeof(float));
 float *qb = malloc((size_t)n * sizeof(float));
 if (!qa || !qb) { free(qa); free(qb); return NAN; }
 dequantize_row_q4_0((const block_q4_0 *)a, qa, n);
 dequantize_row_q8_0((const block_q8_0 *)b, qb, n);
 double sum = 0.0;
 for (int64_t i = 0; i < n; ++i) sum += (double)qa[i] * (double)qb[i];
 free(qa); free(qb);
 return (float)sum;
}
#endif
static double now_s(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (double)t.tv_sec+(double)t.tv_nsec/1e9;}
static uint32_t rng=0x4d465034u;
static uint32_t rnd(void){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
static float fp16_to_fp32(uint16_t h){
 uint32_t sign=(uint32_t)(h&0x8000)<<16,exp=(h>>10)&31,mant=h&1023,u;
 if(exp==0){if(!mant)u=sign;else{int e=-14;while(!(mant&1024)){mant<<=1;e--;}mant&=1023;u=sign|((uint32_t)(e+127)<<23)|(mant<<13);}}
 else if(exp==31)u=sign|0x7f800000u|(mant<<13);
 else u=sign|((exp+112u)<<23)|(mant<<13);
 float f;memcpy(&f,&u,4);return f;
}
static int32_t block_dot_scalar(const block_q4_0*a,const block_q8_0*b){
 int32_t s=0;for(int i=0;i<16;i++){int lo=(a->qs[i]&15)-8,hi=(a->qs[i]>>4)-8;s+=lo*b->qs[i]+hi*b->qs[i+16];}return s;
}
static float dot_scalar(const block_q4_0*a,const block_q8_0*b,int nb){
 float total=0;for(int z=0;z<nb;z++)total+=fp16_to_fp32(a[z].d)*fp16_to_fp32(b[z].d)*(float)block_dot_scalar(&a[z],&b[z]);return total;
}
#if defined(__AVX2__)
__attribute__((target("avx2")))
static int32_t block_dot_avx2(const block_q4_0*a,const block_q8_0*b){
 __m128i p=_mm_loadu_si128((const __m128i*)a->qs);
 __m128i lo=_mm_and_si128(p,_mm_set1_epi8(15));
 __m128i hi=_mm_and_si128(_mm_srli_epi16(p,4),_mm_set1_epi8(15));
 __m256i q4=_mm256_inserti128_si256(_mm256_castsi128_si256(lo),hi,1);
 q4=_mm256_sub_epi8(q4,_mm256_set1_epi8(8));
 __m256i q8=_mm256_loadu_si256((const __m256i*)b->qs);
 __m256i ax=_mm256_sign_epi8(q4,q4),sy=_mm256_sign_epi8(q8,q4);
 __m256i p16=_mm256_maddubs_epi16(ax,sy),p32=_mm256_madd_epi16(p16,_mm256_set1_epi16(1));
 __m128i s=_mm_add_epi32(_mm256_castsi256_si128(p32),_mm256_extracti128_si256(p32,1));
 s=_mm_add_epi32(s,_mm_shuffle_epi32(s,_MM_SHUFFLE(1,0,3,2)));
 s=_mm_add_epi32(s,_mm_shuffle_epi32(s,_MM_SHUFFLE(2,3,0,1)));
 return _mm_cvtsi128_si32(s);
}
static float dot_avx2(const block_q4_0*a,const block_q8_0*b,int nb){
 float total=0;for(int z=0;z<nb;z++)total+=fp16_to_fp32(a[z].d)*fp16_to_fp32(b[z].d)*(float)block_dot_avx2(&a[z],&b[z]);return total;
}
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
static int32_t block_dot_neon(const block_q4_0*a,const block_q8_0*b){
 uint8x16_t p=vld1q_u8(a->qs);
 int8x16_t lo=vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p,vdupq_n_u8(15))),vdupq_n_s8(8));
 int8x16_t hi=vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p,4)),vdupq_n_s8(8));
 int8x16_t ql=vld1q_s8(b->qs),qh=vld1q_s8(b->qs+16);
 int16x8_t p0=vmull_s8(vget_low_s8(lo),vget_low_s8(ql)),p1=vmull_s8(vget_high_s8(lo),vget_high_s8(ql));
 int16x8_t p2=vmull_s8(vget_low_s8(hi),vget_low_s8(qh)),p3=vmull_s8(vget_high_s8(hi),vget_high_s8(qh));
 int32x4_t s0=vpaddlq_s16(p0),s1=vpaddlq_s16(p1),s2=vpaddlq_s16(p2),s3=vpaddlq_s16(p3);
 return vaddvq_s32(vaddq_s32(vaddq_s32(s0,s1),vaddq_s32(s2,s3)));
}
static float dot_neon(const block_q4_0*a,const block_q8_0*b,int nb){
 float total=0;for(int z=0;z<nb;z++)total+=fp16_to_fp32(a[z].d)*fp16_to_fp32(b[z].d)*(float)block_dot_neon(&a[z],&b[z]);return total;
}
#endif
int main(int argc,char**argv){
 int nb=argc>1?atoi(argv[1]):4096;if(nb<1||nb>(1<<20))return 2;
 block_q4_0*a=calloc((size_t)nb,sizeof(*a));block_q8_0*b=calloc((size_t)nb,sizeof(*b));if(!a||!b)return 2;
 for(int z=0;z<nb;z++){
  /* Deterministic finite FP16 scales; Q4_0 and Q8_0 use independent scales. */
  a[z].d=(uint16_t)(0x2800u+(rnd()%0x0800u));b[z].d=(uint16_t)(0x3000u+(rnd()%0x0800u));
  for(int i=0;i<16;i++)a[z].qs[i]=(uint8_t)(rnd()&255);
  for(int i=0;i<32;i++)b[z].qs[i]=(int8_t)((int)(rnd()%255)-127);
 }
 float ref=dot_scalar(a,b,nb);printf("{\"schema\":\"matrixflow-q4_0-scaled-dot-v2\",\"blocks\":%d,\"elements\":%d,\"reference\":%.9g,\"kernels\":[",nb,nb*QK,ref);
 int first=1;
#define RUN_TOL(label,fn,tol) do{double ts[REPEATS];float got=0;for(int r=0;r<REPEATS;r++){double t=now_s();got=fn(a,b,nb);ts[r]=(now_s()-t)*1e3;}if(fabsf(got-ref)>(tol)){fprintf(stderr,"mismatch %s: %.9g != %.9g (tol %.3g)\\n",label,got,ref,(double)(tol));return 3;}for(int i=0;i<REPEATS;i++)for(int j=i+1;j<REPEATS;j++)if(ts[j]<ts[i]){double x=ts[i];ts[i]=ts[j];ts[j]=x;}if(!first)printf(",");first=0;printf("{\\"name\\":\\"%s\\",\\"median_ms\\":%.6f,\\"giga_elements_s\\":%.6f,\\"result\\":%.9g}",label,ts[REPEATS/2],(double)nb*QK/(ts[REPEATS/2]*1e6),got);}while(0)
#define RUN(label,fn) RUN_TOL(label,fn,fmaxf(1e-5f,fabsf(ref)*2e-6f))
 RUN("scalar_scaled_reference",dot_scalar);
#ifdef MATRIXFLOW_WITH_GGML
 RUN_TOL("ggml_canonical_dequant_reference",dot_ggml_dequant_reference,fmaxf(1e-5f,fabsf(ref)*1e-5f));
#endif
#if defined(__AVX2__)
 RUN("avx2_scaled_dot",dot_avx2);
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
 RUN("neon_scaled_dot",dot_neon);
#endif
 printf("]}\n");free(a);free(b);return 0;
}
