// MatrixFlow cache-resident fused LUT: scalar vs unrolled vs AVX2 gather.
// Software benchmark only; CPU instructions/cache accesses remain clocked.
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#define DOMAIN 65536u
#define KEY_COUNT (1u<<20)
#define PASSES 16u
#define TOTAL_OPS ((uint64_t)KEY_COUNT*PASSES)
static volatile uint32_t sink;

static inline uint16_t node(uint8_t a,uint8_t b,uint8_t c,uint8_t d) {
 uint8_t x=(a*a+3u*a+5u)&15u,y=(b*b+3u*b+5u)&15u,z=(c*c+3u*c+5u)&15u,w=(d*d+3u*d+5u)&15u;
 uint8_t m=(x^((y<<1)|(y>>3))^((z<<2)|(z>>2))^((w<<3)|(w>>1)))&15u;
 uint8_t p=(x+3u*y+5u*z+7u*w+m)&15u,r=(m^(p>>1))&3u;
 return (uint16_t)(m|(p<<4)|(r<<8)|((((p+x+z)&3u)!=0u)<<10)|((((y^w^m)&8u)!=0u)<<11));
}
static inline uint32_t fabric(uint32_t k) {
 uint8_t a=(k>>12)&15,b=(k>>8)&15,c=(k>>4)&15,d=k&15;
 uint16_t n0=node(a,b,c,d),n1=node(b,c,d,a),n2=node(c,d,a,b),n3=node(d,a,b,c);
 uint8_t g=((n0>>10)&1u)&((n1>>10)&1u)&((n2>>10)&1u)&((n3>>10)&1u);
 uint8_t dr=((n0>>11)|(n1>>11)|(n2>>11)|(n3>>11))&1u;
 uint8_t r=((n0>>8)^(n1>>8)^(n2>>8)^(n3>>8))&3u;
 uint8_t p=(((n0>>4)&15u)+((n1>>4)&15u)+((n2>>4)&15u)+((n3>>4)&15u))&15u;
 uint8_t s=(n0^n1^n2^n3)&15u;
 return (uint32_t)(g|(dr<<1)|(r<<2)|(p<<4)|(s<<8));
}
static double now_s(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (double)t.tv_sec+(double)t.tv_nsec*1e-9;}
static uint32_t rng(uint32_t*s){*s^=*s<<13;*s^=*s>>17;*s^=*s<<5;return *s;}
static uint32_t *make_table(void){uint32_t*t=aligned_alloc(64,DOMAIN*sizeof(uint32_t));if(!t)return NULL;for(uint32_t k=0;k<DOMAIN;k++)t[k]=fabric(k);return t;}
static uint32_t *make_keys(int sequential){uint32_t*k=malloc(KEY_COUNT*sizeof(uint32_t));if(!k)return NULL;uint32_t s=0x6d667032u;for(uint32_t i=0;i<KEY_COUNT;i++)k[i]=sequential?(i&(DOMAIN-1u)):rng(&s)&(DOMAIN-1u);return k;}
static int verify(const uint32_t*t){for(uint32_t k=0;k<DOMAIN;k++)if(t[k]!=fabric(k)){fprintf(stderr,"VERIFY_FAIL %u\n",k);return 0;}return 1;}
static uint32_t run_scalar(const uint32_t*t,const uint32_t*k){uint32_t acc=0;for(unsigned p=0;p<PASSES;p++){uint32_t salt=(p*0x9e37u)&(DOMAIN-1u);for(uint32_t i=0;i<KEY_COUNT;i++)acc+=t[k[i]^salt];}return acc;}
static uint32_t run_unrolled(const uint32_t*t,const uint32_t*k){uint32_t a=0,b=0,c=0,d=0,e=0,f=0,g=0,h=0;for(unsigned p=0;p<PASSES;p++){uint32_t salt=(p*0x9e37u)&(DOMAIN-1u);for(uint32_t i=0;i<KEY_COUNT;i+=8){a+=t[k[i]^salt];b+=t[k[i+1]^salt];c+=t[k[i+2]^salt];d+=t[k[i+3]^salt];e+=t[k[i+4]^salt];f+=t[k[i+5]^salt];g+=t[k[i+6]^salt];h+=t[k[i+7]^salt];}}return a+b+c+d+e+f+g+h;}
#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2")))
static uint32_t run_avx2(const uint32_t*t,const uint32_t*k){
 __m256i acc=_mm256_setzero_si256();
 for(unsigned p=0;p<PASSES;p++){
  __m256i salt=_mm256_set1_epi32((int)((p*0x9e37u)&(DOMAIN-1u)));
  for(uint32_t i=0;i<KEY_COUNT;i+=8){
   __m256i idx=_mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(k+i)),salt);
   __m256i v=_mm256_i32gather_epi32((const int*)t,idx,4);
   acc=_mm256_add_epi32(acc,v);
  }
 }
 uint32_t lanes[8];_mm256_storeu_si256((__m256i*)lanes,acc);
 return lanes[0]+lanes[1]+lanes[2]+lanes[3]+lanes[4]+lanes[5]+lanes[6]+lanes[7];
}
#endif
static double median5(double v[5]){for(unsigned i=0;i<5;i++)for(unsigned j=i+1;j<5;j++)if(v[j]<v[i]){double x=v[i];v[i]=v[j];v[j]=x;}return v[2];}
static void report(const char*pattern,const char*mode,uint32_t value,double sec){sink^=value;printf("VECTOR_CASE pattern=%s mode=%s ops=%llu median_seconds=%.6f ops_per_second=%.0f ns_per_op=%.3f checksum=%u\n",pattern,mode,(unsigned long long)TOTAL_OPS,sec,(double)TOTAL_OPS/sec,sec*1e9/(double)TOTAL_OPS,value);}
static void bench_pattern(const char*pattern,const uint32_t*t,const uint32_t*k,int avx2){
 double ts[5],tu[5],tv[5];uint32_t ref=0,u=0,v=0;
 for(unsigned rep=0;rep<5;rep++){
  for(unsigned slot=0;slot<(avx2?3u:2u);slot++){
   unsigned mode=(slot+rep)% (avx2?3u:2u);double begin;uint32_t value;
   if(mode==0){begin=now_s();value=run_scalar(t,k);ts[rep]=now_s()-begin;if(rep==0)ref=value;else if(value!=ref){fprintf(stderr,"CHECKSUM_MISMATCH scalar repeat\n");exit(3);}}
   else if(mode==1){begin=now_s();value=run_unrolled(t,k);tu[rep]=now_s()-begin;if(value!=ref){fprintf(stderr,"CHECKSUM_MISMATCH unrolled\n");exit(4);}u=value;}
#if defined(__x86_64__) || defined(__i386__)
   else {begin=now_s();value=run_avx2(t,k);tv[rep]=now_s()-begin;if(value!=ref){fprintf(stderr,"CHECKSUM_MISMATCH avx2\n");exit(5);}v=value;}
#endif
  }
 }
 report(pattern,"scalar",ref,median5(ts));
 report(pattern,"unrolled8",u,median5(tu));
#if defined(__x86_64__) || defined(__i386__)
 if(avx2)report(pattern,"avx2_gather8",v,median5(tv));
#else
 (void)avx2;
#endif
}
int main(void){
 uint32_t*t=make_table(),*random=make_keys(0),*seq=make_keys(1);if(!t||!random||!seq)return 2;
 if(!verify(t)){return 3;}
 printf("MATRIXFLOW_VECTOR_LUT_VERIFY_PASS domain=%u table_bytes=%u key_count=%u key_bytes=%u passes=%u\n",DOMAIN,DOMAIN*4u,KEY_COUNT,KEY_COUNT*4u,PASSES);
 int avx2=0;
#if defined(__x86_64__) || defined(__i386__)
 avx2=!!__builtin_cpu_supports("avx2");
#endif
 printf("CPU_FEATURE avx2=%d\n",avx2);
 bench_pattern("random",t,random,avx2);
 bench_pattern("sequential",t,seq,avx2);
 printf("MATRIXFLOW_VECTOR_LUT_PASS sink=%u\n",sink);
 free(t);free(random);free(seq);return 0;
}
