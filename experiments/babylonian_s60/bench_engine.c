#define _POSIX_C_SOURCE 200809L
#include "s60_engine.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define REPS 3u
static uint32_t rng=0x6050C0DEu;
static uint32_t rnd(void){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (double)t.tv_sec+(double)t.tv_nsec*1e-9;}
static void ref(const uint8_t*a,const uint8_t*b,const uint8_t*c,const uint8_t*ci,
                uint8_t*s,uint8_t*co,size_t n,size_t stages){
    uint8_t *x=malloc(n),*y=malloc(n),*cx=malloc(n),*cy=malloc(n);
    if(!x||!y||!cx||!cy)exit(2);
    for(size_t i=0;i<n;++i){unsigned v=a[i]+b[i]+ci[i];x[i]=v%60u;cx[i]=v/60u;}
    for(size_t st=1;st<stages;++st){
        for(size_t i=0;i<n;++i){unsigned v=x[i]+c[i]+cx[i];y[i]=v%60u;cy[i]=v/60u;}
        uint8_t*t=x;x=y;y=t;t=cx;cx=cy;cy=t;
    }
    memcpy(s,x,n);memcpy(co,cx,n);free(x);free(y);free(cx);free(cy);
}
static int cmp(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return (x>y)-(x<y);}
static const char *kn(S60Kernel k){return k==S60_KERNEL_BINARY_FLAT?"flat":k==S60_KERNEL_BINARY_CACHE_TILED?"cache_tiled":"six_plane";}
int main(void){
#if defined(__aarch64__)
    const char *arch="arm64";
#elif defined(__x86_64__)
    const char *arch="x86_64";
#else
    const char *arch="unknown";
#endif
    const size_t sizes[]={256u<<10,1u<<20};
    const size_t stages[]={8u,128u};
    const S60Kernel kernels[]={S60_KERNEL_BINARY_FLAT,S60_KERNEL_BINARY_CACHE_TILED,S60_KERNEL_ARM64_SIX_PLANE_CHAIN};
    puts("{\"record\":\"s60_engine_benchmark_header\",\"architecture\":\""
         );
    printf("%s\",\"repetitions\":%u}\n",arch,REPS);
    for(size_t si=0;si<2;++si)for(size_t ti=0;ti<2;++ti){
        size_t n=sizes[si],st=stages[ti];
        uint8_t *a=malloc(n),*b=malloc(n),*c=malloc(n),*ci=malloc(n);
        uint8_t *out=malloc(n),*carry=malloc(n),*want=malloc(n),*wc=malloc(n);
        if(!a||!b||!c||!ci||!out||!carry||!want||!wc)return 2;
        for(size_t i=0;i<n;++i){a[i]=rnd()%60u;b[i]=rnd()%60u;c[i]=rnd()%60u;ci[i]=rnd()&1u;}
        ref(a,b,c,ci,want,wc,n,st);
        S60Engine *e=s60_engine_create(n);if(!e)return 2;
        for(size_t ki=0;ki<3;++ki){
            S60Kernel k=kernels[ki];
            if(k==S60_KERNEL_ARM64_SIX_PLANE_CHAIN && n%64u)continue;
            double samples[REPS];
            for(unsigned r=0;r<REPS;++r){
                double t=now();
                int rc=s60_engine_execute_kernel(e,k,a,b,c,ci,out,carry,n,st,4096u);
                samples[r]=now()-t;
                if(rc!=(int)k||memcmp(out,want,n)||memcmp(carry,wc,n)){
                    fprintf(stderr,"correctness failure: %s n=%zu stages=%zu\n",kn(k),n,st);return 3;
                }
            }
            qsort(samples,REPS,sizeof(double),cmp);
            printf("{\"record\":\"s60_engine_benchmark\",\"architecture\":\"%s\",\"bytes_per_array\":%zu,\"stages\":%zu,\"kernel\":\"%s\",\"median_seconds\":%.9f,\"correctness\":\"passed\"}\n",
                   arch,n,st,kn(k),samples[REPS/2]);
        }
        s60_engine_destroy(e);free(a);free(b);free(c);free(ci);free(out);free(carry);free(want);free(wc);
    }
    puts("{\"record\":\"s60_engine_benchmark_completion\",\"correctness\":\"passed\"}");
    return 0;
}
