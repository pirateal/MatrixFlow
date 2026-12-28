#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define W 640u
#define H 360u
#define N (W*H)
#define FRAMES 1000u
#define RING 4u /* bounded queue capacity; policy semantics are mutex-protected */
typedef void(*kernel)(const uint8_t*,const uint8_t*,const uint8_t*,const uint8_t*,uint8_t*,size_t);
typedef enum { DROP_NEWEST, BLOCK_PRODUCER, DROP_OLDEST } policy;
typedef struct {uint8_t *p[4],*o;double stamp;} slot;
typedef struct {
 slot s[RING]; pthread_mutex_t lock; pthread_cond_t not_empty,not_full;
 uint64_t head,tail,count,drops,processed,max_depth;
 int done; uint32_t seed; unsigned consumer_delay_us; policy mode;
 double *lat;
} pipe_t;
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return(double)t.tv_sec*1e9+t.tv_nsec;}
static int cmp(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return(x>y)-(x<y);}
static uint64_t hash(const uint8_t*p,size_t n){uint64_t h=1469598103934665603ULL;for(size_t i=0;i<n;i++){h^=p[i];h*=1099511628211ULL;}return h;}
static uint32_t rng(uint32_t*s){*s^=*s<<13;*s^=*s>>17;*s^=*s<<5;return*s;}
static void scalar(const uint8_t*a,const uint8_t*b,const uint8_t*c,const uint8_t*d,uint8_t*o,size_t n){for(size_t i=0;i<n;i++){unsigned l=((a[i]&15)+(b[i]&15)+(c[i]&15)+(d[i]&15))&15,h=((a[i]>>4)+(b[i]>>4)+(c[i]>>4)+(d[i]>>4))&15;o[i]=(uint8_t)((h<<4)|l);}}
#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2"))) static void avx2(const uint8_t*a,const uint8_t*b,const uint8_t*c,const uint8_t*d,uint8_t*o,size_t n){size_t i=0;const __m256i m=_mm256_set1_epi8(15),hm=_mm256_set1_epi8((char)0xf0);for(;i+32<=n;i+=32){__m256i x=_mm256_loadu_si256((const __m256i*)(a+i)),y=_mm256_loadu_si256((const __m256i*)(b+i)),z=_mm256_loadu_si256((const __m256i*)(c+i)),w=_mm256_loadu_si256((const __m256i*)(d+i));__m256i l=_mm256_add_epi8(_mm256_add_epi8(_mm256_and_si256(x,m),_mm256_and_si256(y,m)),_mm256_add_epi8(_mm256_and_si256(z,m),_mm256_and_si256(w,m)));__m256i h=_mm256_add_epi8(_mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(x,4),m),_mm256_and_si256(_mm256_srli_epi16(y,4),m)),_mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(z,4),m),_mm256_and_si256(_mm256_srli_epi16(w,4),m)));_mm256_storeu_si256((__m256i*)(o+i),_mm256_or_si256(_mm256_and_si256(l,m),_mm256_and_si256(_mm256_slli_epi16(h,4),hm)));}scalar(a+i,b+i,c+i,d+i,o+i,n-i);}
__attribute__((target("avx512f,avx512bw"))) static void avx512(const uint8_t*a,const uint8_t*b,const uint8_t*c,const uint8_t*d,uint8_t*o,size_t n){size_t i=0;const __m512i m=_mm512_set1_epi8(15),hm=_mm512_set1_epi8((char)0xf0);for(;i+64<=n;i+=64){__m512i x=_mm512_loadu_si512(a+i),y=_mm512_loadu_si512(b+i),z=_mm512_loadu_si512(c+i),w=_mm512_loadu_si512(d+i);__m512i l=_mm512_add_epi8(_mm512_add_epi8(_mm512_and_si512(x,m),_mm512_and_si512(y,m)),_mm512_add_epi8(_mm512_and_si512(z,m),_mm512_and_si512(w,m)));__m512i h=_mm512_add_epi8(_mm512_add_epi8(_mm512_and_si512(_mm512_srli_epi16(x,4),m),_mm512_and_si512(_mm512_srli_epi16(y,4),m)),_mm512_add_epi8(_mm512_and_si512(_mm512_srli_epi16(z,4),m),_mm512_and_si512(_mm512_srli_epi16(w,4),m)));_mm512_storeu_si512(o+i,_mm512_or_si512(_mm512_and_si512(l,m),_mm512_and_si512(_mm512_slli_epi16(h,4),hm)));}scalar(a+i,b+i,c+i,d+i,o+i,n-i);}
#endif
static void*produce(void*v){
 pipe_t*p=v;
 for(unsigned q=0;q<FRAMES;q++){
  pthread_mutex_lock(&p->lock);
  if(p->mode==BLOCK_PRODUCER) while(p->count==RING) pthread_cond_wait(&p->not_full,&p->lock);
  if(p->mode==DROP_NEWEST && p->count==RING){p->drops++;pthread_mutex_unlock(&p->lock);continue;}
  if(p->mode==DROP_OLDEST && p->count==RING){p->tail++;p->count--;p->drops++;}
  slot*z=&p->s[p->head%RING];
  for(size_t i=0;i<N;i++)for(int k=0;k<4;k++)z->p[k][i]=(uint8_t)rng(&p->seed);
  z->stamp=now();p->head++;p->count++;if(p->count>p->max_depth)p->max_depth=p->count;
  pthread_cond_signal(&p->not_empty);pthread_mutex_unlock(&p->lock);
 }
 pthread_mutex_lock(&p->lock);p->done=1;pthread_cond_broadcast(&p->not_empty);pthread_cond_broadcast(&p->not_full);pthread_mutex_unlock(&p->lock);return NULL;
}
static const char*policy_name(policy m){return m==DROP_NEWEST?"drop_newest":m==BLOCK_PRODUCER?"block":"drop_oldest";}
static int run(const char*backend,kernel fn,policy mode,unsigned delay){
 pipe_t p={0};p.mode=mode;p.consumer_delay_us=delay;p.seed=0x6d2b79f5u;p.lat=calloc(FRAMES,sizeof(double));if(!p.lat)return 2;
 pthread_mutex_init(&p.lock,NULL);pthread_cond_init(&p.not_empty,NULL);pthread_cond_init(&p.not_full,NULL);
 for(unsigned r=0;r<RING;r++){for(int k=0;k<4;k++)p.s[r].p[k]=aligned_alloc(64,N);p.s[r].o=aligned_alloc(64,N);for(int k=0;k<4;k++)if(!p.s[r].p[k])return 2;if(!p.s[r].o)return 2;}
 pthread_t th;if(pthread_create(&th,NULL,produce,&p))return 3;
 struct timespec cpu0,cpu1;clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&cpu0);double start=now();uint64_t sum=0;
 for(;;){
  pthread_mutex_lock(&p.lock);
  while(p.count==0&&!p.done)pthread_cond_wait(&p.not_empty,&p.lock);
  if(p.count==0&&p.done){pthread_mutex_unlock(&p.lock);break;}
  uint64_t idx=p.tail++;slot*z=&p.s[idx%RING];p.count--;pthread_cond_signal(&p.not_full);pthread_mutex_unlock(&p.lock);
  fn(z->p[0],z->p[1],z->p[2],z->p[3],z->o,N);p.lat[p.processed++]=now()-z->stamp;
  if(delay){struct timespec ts={delay/1000000u,(long)(delay%1000000u)*1000L};nanosleep(&ts,NULL);}
  sum^=hash(z->o,N)+(p.processed*0x9e3779b97f4a7c15ULL);
 }
 pthread_join(th,NULL);double sec=(now()-start)/1e9;clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&cpu1);
 double cpu=((cpu1.tv_sec-cpu0.tv_sec)+(cpu1.tv_nsec-cpu0.tv_nsec)/1e9)/sec;
 qsort(p.lat,p.processed,sizeof(double),cmp);
 double p50=p.processed?p.lat[p.processed/2]/1e6:0,p95=p.processed?p.lat[p.processed*95/100]/1e6:0,p99=p.processed?p.lat[p.processed*99/100]/1e6:0;
 printf("{\"pipeline\":\"spsc_640x360\",\"backend\":\"%s\",\"policy\":\"%s\",\"consumer_delay_us\":%u,\"offered_frames\":%u,\"processed_frames\":%llu,\"dropped_frames\":%llu,\"fps\":%.2f,\"latency_p50_ms\":%.3f,\"latency_p95_ms\":%.3f,\"latency_p99_ms\":%.3f,\"ring_working_set_bytes\":%u,\"max_queue_depth\":%llu,\"cpu_wall_ratio\":%.4f,\"checksum\":\"%016llx\"}\n",backend,policy_name(mode),delay,FRAMES,(unsigned long long)p.processed,(unsigned long long)p.drops,(double)p.processed/sec,p50,p95,p99,RING*N*5u,(unsigned long long)p.max_depth,cpu,(unsigned long long)sum);
 int rc=p.processed+p.drops==FRAMES?0:4;
 for(unsigned r=0;r<RING;r++){for(int k=0;k<4;k++)free(p.s[r].p[k]);free(p.s[r].o);}free(p.lat);
 pthread_cond_destroy(&p.not_empty);pthread_cond_destroy(&p.not_full);pthread_mutex_destroy(&p.lock);return rc;
}
int main(void){
 uint8_t*a=aligned_alloc(64,N),*b=aligned_alloc(64,N),*c=aligned_alloc(64,N),*d=aligned_alloc(64,N),*r=aligned_alloc(64,N),*o=aligned_alloc(64,N);if(!a||!b||!c||!d||!r||!o)return 2;
 uint32_t seed=7;for(size_t i=0;i<N;i++){a[i]=(uint8_t)rng(&seed);b[i]=(uint8_t)rng(&seed);c[i]=(uint8_t)rng(&seed);d[i]=(uint8_t)rng(&seed);}
 scalar(a,b,c,d,r,N);kernel fn=scalar;const char*name="scalar";
#if defined(__x86_64__) || defined(__i386__)
 __builtin_cpu_init();if(__builtin_cpu_supports("avx512f")&&__builtin_cpu_supports("avx512bw")){fn=avx512;name="avx512";}else if(__builtin_cpu_supports("avx2")){fn=avx2;name="avx2";}
#endif
 fn(a,b,c,d,o,N);if(memcmp(r,o,N)){fprintf(stderr,"kernel mismatch\n");return 5;}
 printf("{\"schema\":\"matrixflow-spsc-media-v3\",\"frame_bytes\":%u,\"ring_slots\":%u,\"correctness\":\"PASS\",\"backend\":\"%s\"}\n",N,RING,name);
 policy modes[]={DROP_NEWEST,BLOCK_PRODUCER,DROP_OLDEST};int rc=0;
 for(size_t q=0;q<3;q++){unsigned delay=modes[q]==BLOCK_PRODUCER?2000u:2000u;rc=run("scalar",scalar,modes[q],delay);if(rc)return rc;rc=run(name,fn,modes[q],delay);if(rc)return rc;}
 free(a);free(b);free(c);free(d);free(r);free(o);return rc;
}
