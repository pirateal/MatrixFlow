#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <inttypes.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#define QK 32
#define REPEATS 7
typedef struct { uint16_t d; uint8_t qs[16]; } block_q4_0;
typedef struct { uint16_t d; int8_t qs[32]; } block_q8_0;
static double now_s(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (double)t.tv_sec+(double)t.tv_nsec/1e9;}
static uint32_t rng=0x4d465034u;
static uint32_t rnd(void){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
/* GGML Q4_0: low nibbles encode elements 0..15, high nibbles 16..31;
   each stored 4-bit value is offset by 8. Scales are 1.0 here, isolating
   the exact integer dot-product core rather than floating scale handling. */
static int32_t dot_scalar(const block_q4_0 * restrict a,const block_q8_0 * restrict b,int nb){
 int32_t total=0;for(int z=0;z<nb;z++){int32_t sum=0;for(int i=0;i<16;i++){int lo=(a[z].qs[i]&15)-8,hi=(a[z].qs[i]>>4)-8;sum+=lo*b[z].qs[i]+hi*b[z].qs[i+16];}total+=sum;}return total;
}
#if defined(__AVX2__)
__attribute__((target("avx2")))
static int32_t dot_avx2(const block_q4_0 * restrict a,const block_q8_0 * restrict b,int nb){
 const __m256i mask=_mm256_set1_epi8(15),eight=_mm256_set1_epi8(8),ones=_mm256_set1_epi16(1);int32_t total=0;
 for(int z=0;z<nb;z++){
  __m128i p=_mm_loadu_si128((const __m128i*)a[z].qs);
  __m128i lo=_mm_and_si128(p,_mm_set1_epi8(15));
  __m128i hi=_mm_and_si128(_mm_srli_epi16(p,4),_mm_set1_epi8(15));
  (void)mask;
  __m256i q4=_mm256_inserti128_si256(_mm256_castsi128_si256(lo),hi,1);
  q4=_mm256_sub_epi8(q4,eight);
  __m256i q8=_mm256_loadu_si256((const __m256i*)b[z].qs);
  __m256i ax=_mm256_sign_epi8(q4,q4),sy=_mm256_sign_epi8(q8,q4);
  __m256i p16=_mm256_maddubs_epi16(ax,sy),p32=_mm256_madd_epi16(p16,ones);
  __m128i s=_mm_add_epi32(_mm256_castsi256_si128(p32),_mm256_extracti128_si256(p32,1));
  s=_mm_add_epi32(s,_mm_shuffle_epi32(s,_MM_SHUFFLE(1,0,3,2)));
  s=_mm_add_epi32(s,_mm_shuffle_epi32(s,_MM_SHUFFLE(2,3,0,1)));
  total+=_mm_cvtsi128_si32(s);
 }return total;
}
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
static int32_t dot_neon(const block_q4_0 * restrict a,const block_q8_0 * restrict b,int nb){
 int32_t total=0;const int8x16_t eight=vdupq_n_s8(8);
 for(int z=0;z<nb;z++){
  uint8x16_t p=vld1q_u8(a[z].qs);
  int8x16_t lo=vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p,vdupq_n_u8(15))),eight);
  int8x16_t hi=vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p,4)),eight);
  int8x16_t ql=vld1q_s8(b[z].qs),qh=vld1q_s8(b[z].qs+16);
  int16x8_t p0=vmull_s8(vget_low_s8(lo),vget_low_s8(ql)),p1=vmull_s8(vget_high_s8(lo),vget_high_s8(ql));
  int16x8_t p2=vmull_s8(vget_low_s8(hi),vget_low_s8(qh)),p3=vmull_s8(vget_high_s8(hi),vget_high_s8(qh));
  int32x4_t s0=vpaddlq_s16(p0),s1=vpaddlq_s16(p1),s2=vpaddlq_s16(p2),s3=vpaddlq_s16(p3);
  total+=vaddvq_s32(vaddq_s32(vaddq_s32(s0,s1),vaddq_s32(s2,s3)));
 }return total;
}
#endif
int main(int argc,char **argv){
 int nb=argc>1?atoi(argv[1]):4096;if(nb<1||nb>(1<<20))return 2;
 block_q4_0 *a=calloc((size_t)nb,sizeof(*a));block_q8_0 *b=calloc((size_t)nb,sizeof(*b));if(!a||!b)return 2;
 for(int z=0;z<nb;z++){a[z].d=b[z].d=0x3c00;for(int i=0;i<16;i++)a[z].qs[i]=(uint8_t)(rnd()&255);for(int i=0;i<32;i++)b[z].qs[i]=(int8_t)((int)(rnd()%255)-127);}
 int32_t ref=dot_scalar(a,b,nb);printf("{\"schema\":\"matrixflow-q4_0-dot-v1\",\"blocks\":%d,\"elements\":%d,\"reference_checksum\":%" PRId32 ",\"kernels\":[",nb,nb*QK,ref);
 int first=1;
#define RUN(label,fn) do{double ts[REPEATS];int32_t got=0;for(int r=0;r<REPEATS;r++){double t=now_s();got=fn(a,b,nb);ts[r]=(now_s()-t)*1e3;}if(got!=ref){fprintf(stderr,"mismatch %s: %" PRId32 " != %" PRId32 "\n",label,got,ref);return 3;}for(int i=0;i<REPEATS;i++)for(int j=i+1;j<REPEATS;j++)if(ts[j]<ts[i]){double x=ts[i];ts[i]=ts[j];ts[j]=x;}if(!first)printf(",");first=0;printf("{\"name\":\"%s\",\"median_ms\":%.6f,\"giga_elements_s\":%.6f,\"checksum\":%" PRId32 "}",label,ts[REPEATS/2],(double)nb*QK/(ts[REPEATS/2]*1e6),got);}while(0)
 RUN("scalar_reference",dot_scalar);
#if defined(__AVX2__)
 RUN("avx2_maddubs",dot_avx2);
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
 RUN("arm_neon",dot_neon);
#endif
 printf("]}\n");free(a);free(b);return 0;
}
