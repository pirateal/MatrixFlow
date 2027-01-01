#define _POSIX_C_SOURCE 200809L
#include "matrixflow_kernel_registry.h"
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec ts;
    if(clock_gettime(CLOCK_MONOTONIC,&ts)!=0) return 0.0;
    return (double)ts.tv_sec+(double)ts.tv_nsec/1e9;
}
static double median5(double v[5]) {
    for(size_t i=1;i<5;++i){double x=v[i];size_t j=i;while(j&&v[j-1]>x){v[j]=v[j-1];--j;}v[j]=x;}
    return v[2];
}
static uint64_t hash(const uint32_t *p,size_t n) {
    uint64_t h=UINT64_C(1469598103934665603);
    for(size_t i=0;i<n;++i){h^=p[i];h*=UINT64_C(1099511628211);}
    return h;
}
int main(void) {
    const size_t sizes[]={64,256,4096,1048576,4194304};
    const mf_kernel_descriptor *scalar=mf_kernel_registry_at(0);
    const mf_kernel_descriptor *unrolled=mf_kernel_registry_at(1);
    if(!scalar||!unrolled) return 2;
    puts("{\"schema\":\"matrixflow-kernel-registry-bench-v1\",\"repeats\":5,\"results\":[");
    for(size_t s=0;s<sizeof(sizes)/sizeof(sizes[0]);++s) {
        size_t n=sizes[s],bytes=n*sizeof(uint32_t);
        uint32_t *a=aligned_alloc(64,(bytes+63u)&~(size_t)63u);
        uint32_t *b=aligned_alloc(64,(bytes+63u)&~(size_t)63u);
        uint32_t *x=aligned_alloc(64,(bytes+63u)&~(size_t)63u);
        uint32_t *y=aligned_alloc(64,(bytes+63u)&~(size_t)63u);
        if(!a||!b||!x||!y) return 3;
        for(size_t i=0;i<n;++i){a[i]=(uint32_t)(i*2654435761u);b[i]=(uint32_t)(i*17u+9u);}
        const mf_kernel_descriptor *selected=mf_kernel_select("add_u32",
#if defined(__aarch64__)
            "aarch64",
#else
            "x86_64",
#endif
            0,n);
        double st[5],ut[5];
        for(size_t q=0;q<5;++q) {
            double t=now();scalar->run(a,b,x,n);st[q]=now()-t;
            t=now();unrolled->run(a,b,y,n);ut[q]=now()-t;
        }
        if(memcmp(x,y,bytes)!=0) return 4;
        uint64_t digest=hash(x,n);
        double sm=median5(st),um=median5(ut);
        printf("%s{\"elements\":%zu,\"selected\":\"%s\","
               "\"scalar_median_ns\":%.3f,\"unrolled_median_ns\":%.3f,"
               "\"scalar_GB_s\":%.3f,\"unrolled_GB_s\":%.3f,"
               "\"unrolled_speedup\":%.4f,\"checksum\":\"%016" PRIx64 "\",\"correct\":true}",
               s?",":"",n,selected?selected->kernel_id:"none",
               sm*1e9,um*1e9,(double)(3u*bytes)/sm/1e9,
               (double)(3u*bytes)/um/1e9,sm/um,digest);
        free(a);free(b);free(x);free(y);
    }
    puts("]}");
    return 0;
}
