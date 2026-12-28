// MatrixFlow cache-resident FP4 fabric: concurrent controller workers.
// Shared read-only truth table; independent request streams. CPU remains clocked.
#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#define DOMAIN 65536u
#define KEY_COUNT (1u<<18)
#define PASSES 8u
#define REPEATS 3u
#define MAX_WORKERS 4u
#define TOTAL_PER_WORKER ((uint64_t)KEY_COUNT*PASSES)
static pthread_barrier_t start_barrier,finish_barrier;
static const uint32_t *shared_table,*shared_keys;
static unsigned active_workers;
static int use_avx2;
static uint32_t results[MAX_WORKERS][REPEATS];
static unsigned current_rep;
static volatile uint32_t sink;

static inline uint16_t node(uint8_t a,uint8_t b,uint8_t c,uint8_t d){
 uint8_t x=(a*a+3u*a+5u)&15u,y=(b*b+3u*b+5u)&15u,z=(c*c+3u*c+5u)&15u,w=(d*d+3u*d+5u)&15u;
 uint8_t m=(x^((y<<1)|(y>>3))^((z<<2)|(z>>2))^((w<<3)|(w>>1)))&15u;
 uint8_t p=(x+3u*y+5u*z+7u*w+m)&15u,r=(m^(p>>1))&3u;
 return (uint16_t)(m|(p<<4)|(r<<8)|((((p+x+z)&3u)!=0u)<<10)|((((y^w^m)&8u)!=0u)<<11));
}
static inline uint32_t fabric(uint32_t k){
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
static uint32_t *make_table(void){uint32_t*t=aligned_alloc(64,DOMAIN*4u);if(!t)return NULL;for(uint32_t k=0;k<DOMAIN;k++)t[k]=fabric(k);return t;}
static uint32_t *make_keys(int sequential){uint32_t*k=malloc(KEY_COUNT*4u);if(!k)return NULL;uint32_t s=0x6d667034u;for(uint32_t i=0;i<KEY_COUNT;i++)k[i]=sequential?(i&(DOMAIN-1u)):rng(&s)&(DOMAIN-1u);return k;}
static uint32_t calculate_scalar(unsigned id,const uint32_t*keys){
 uint32_t sum=0,salt0=(id*0x1357u)&(DOMAIN-1u);
 for(unsigned p=0;p<PASSES;p++){uint32_t salt=salt0^((p*0x9e37u)&(DOMAIN-1u));for(uint32_t i=0;i<KEY_COUNT;i++)sum+=shared_table[keys[i]^salt];}
 return sum;
}
#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2")))
static uint32_t calculate_avx2(unsigned id,const uint32_t*keys){
 __m256i acc=_mm256_setzero_si256();uint32_t salt0=(id*0x1357u)&(DOMAIN-1u);
 for(unsigned p=0;p<PASSES;p++){__m256i salt=_mm256_set1_epi32((int)(salt0^((p*0x9e37u)&(DOMAIN-1u))));for(uint32_t i=0;i<KEY_COUNT;i+=8){__m256i idx=_mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(keys+i)),salt);__m256i v=_mm256_i32gather_epi32((const int*)shared_table,idx,4);acc=_mm256_add_epi32(acc,v);}}
 uint32_t lanes[8];_mm256_storeu_si256((__m256i*)lanes,acc);return lanes[0]+lanes[1]+lanes[2]+lanes[3]+lanes[4]+lanes[5]+lanes[6]+lanes[7];
}
#endif
static void *worker(void *arg){
 unsigned id=(unsigned)(uintptr_t)arg;
 for(unsigned rep=0;rep<REPEATS;rep++){
  pthread_barrier_wait(&start_barrier);
  uint32_t v;
#if defined(__x86_64__) || defined(__i386__)
  v=use_avx2?calculate_avx2(id,shared_keys):calculate_scalar(id,shared_keys);
#else
  v=calculate_scalar(id,shared_keys);
#endif
  results[id][rep]=v;
  pthread_barrier_wait(&finish_barrier);
 }
 return NULL;
}
static uint32_t expected(unsigned id,const uint32_t*keys){return calculate_scalar(id,keys);}
static int verify_table(const uint32_t*t){for(uint32_t k=0;k<DOMAIN;k++)if(t[k]!=fabric(k))return 0;return 1;}
static void run_case(const char*pattern,unsigned workers,int avx2,const uint32_t*t,const uint32_t*keys){
 shared_table=t;shared_keys=keys;active_workers=workers;use_avx2=avx2;
 pthread_t th[MAX_WORKERS];pthread_barrier_init(&start_barrier,NULL,workers+1);pthread_barrier_init(&finish_barrier,NULL,workers+1);
 for(unsigned i=0;i<workers;i++)if(pthread_create(&th[i],NULL,worker,(void*)(uintptr_t)i)!=0){fprintf(stderr,"THREAD_CREATE_FAIL\n");exit(6);}
 double times[REPEATS];
 for(unsigned rep=0;rep<REPEATS;rep++){
  double begin=now_s();pthread_barrier_wait(&start_barrier);pthread_barrier_wait(&finish_barrier);times[rep]=now_s()-begin;
  for(unsigned i=0;i<workers;i++){uint32_t e=expected(i,keys);if(results[i][rep]!=e){fprintf(stderr,"WORKER_VERIFY_FAIL id=%u rep=%u expected=%u actual=%u\n",i,rep,e,results[i][rep]);exit(7);}sink^=results[i][rep];}
 }
 for(unsigned i=0;i<workers;i++)pthread_join(th[i],NULL);
 pthread_barrier_destroy(&start_barrier);pthread_barrier_destroy(&finish_barrier);
 for(unsigned i=0;i<REPEATS;i++)for(unsigned j=i+1;j<REPEATS;j++)if(times[j]<times[i]){double z=times[i];times[i]=times[j];times[j]=z;}
 double med=times[1];uint64_t ops=TOTAL_PER_WORKER*workers;
 printf("PARALLEL_CASE pattern=%s mode=%s workers=%u ops=%llu median_seconds=%.6f ops_per_second=%.0f ns_per_op=%.3f\n",pattern,avx2?"avx2_gather8":"scalar",workers,(unsigned long long)ops,med,(double)ops/med,med*1e9/(double)ops);
}
int main(void){
 uint32_t*t=make_table(),*random=make_keys(0),*seq=make_keys(1);if(!t||!random||!seq)return 2;
 if(!verify_table(t)){fprintf(stderr,"TABLE_VERIFY_FAIL\n");return 3;}
#if defined(__x86_64__) || defined(__i386__)
 int avx2=!!__builtin_cpu_supports("avx2");
#else
 int avx2=0;
#endif
 printf("MATRIXFLOW_PARALLEL_TABLE_VERIFY_PASS table_bytes=%u key_count=%u key_bytes=%u avx2=%d\n",DOMAIN*4u,KEY_COUNT,KEY_COUNT*4u,avx2);
 const unsigned counts[]={1,2,4};
 for(unsigned p=0;p<2;p++){const char*name=p?"sequential":"random";const uint32_t*keys=p?seq:random;for(unsigned c=0;c<3;c++){run_case(name,counts[c],0,t,keys);if(avx2)run_case(name,counts[c],1,t,keys);}}
 printf("MATRIXFLOW_PARALLEL_PASS sink=%u\n",sink);
 free(t);free(random);free(seq);return 0;
}
