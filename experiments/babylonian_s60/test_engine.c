#define _POSIX_C_SOURCE 200809L
#include "s60_engine.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint32_t rng=0x60A1B2C3u;
static uint32_t next_u32(void){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
static void fill(uint8_t *p,size_t n,int carry){
    for(size_t i=0;i<n;++i)p[i]=(uint8_t)(carry?(next_u32()&1u):(next_u32()%60u));
}
static void reference(const uint8_t *a,const uint8_t *b,const uint8_t *c,
                      const uint8_t *ci,uint8_t *s,uint8_t *co,
                      size_t n,size_t stages){
    uint8_t *ss=(uint8_t *)malloc(n),*cc=(uint8_t *)malloc(n);
    uint8_t *ns=(uint8_t *)malloc(n),*nc=(uint8_t *)malloc(n);
    assert(ss&&cc&&ns&&nc);
    for(size_t i=0;i<n;++i){unsigned v=a[i]+b[i]+ci[i];ss[i]=(uint8_t)(v%60u);cc[i]=(uint8_t)(v/60u);}
    for(size_t st=1;st<stages;++st){
        for(size_t i=0;i<n;++i){unsigned v=ss[i]+c[i]+cc[i];ns[i]=(uint8_t)(v%60u);nc[i]=(uint8_t)(v/60u);}
        uint8_t *t=ss;ss=ns;ns=t;t=cc;cc=nc;nc=t;
    }
    for(size_t i=0;i<n;++i){s[i]=ss[i];co[i]=cc[i];}
    free(ss);free(cc);free(ns);free(nc);
}
static void run_case(S60Engine *e,size_t n,S60Workload w,
                     S60Kernel expected){
    uint8_t *a=malloc(n),*b=malloc(n),*c=malloc(n),*ci=malloc(n);
    uint8_t *got=malloc(n),*gc=malloc(n),*want=malloc(n),*wc=malloc(n);
    assert(a&&b&&c&&ci&&got&&gc&&want&&wc);
    fill(a,n,0);fill(b,n,0);fill(c,n,0);fill(ci,n,1);
    reference(a,b,c,ci,want,wc,n,w.chain_stages);
    int actual=s60_engine_execute(e,&w,a,b,c,ci,got,gc,n);
    assert(actual==(int)expected);
    for(size_t i=0;i<n;++i)assert(got[i]==want[i]&&gc[i]==wc[i]);
    actual=s60_engine_execute_kernel(e,expected,a,b,c,ci,got,gc,n,
                                     w.chain_stages,4096u);
    assert(actual==(int)expected);
    for(size_t i=0;i<n;++i)assert(got[i]==want[i]&&gc[i]==wc[i]);
    free(a);free(b);free(c);free(ci);free(got);free(gc);free(want);free(wc);
}

static void run_exhaustive_plane(S60Engine *e){
    const size_t n=7232u;
    uint8_t *a=malloc(n),*b=malloc(n),*c=malloc(n),*ci=malloc(n);
    uint8_t *got=malloc(n),*gc=malloc(n),*want=malloc(n),*wc=malloc(n);
    assert(a&&b&&c&&ci&&got&&gc&&want&&wc);
    for(size_t i=0;i<n;++i){
        size_t pair=i%3600u;
        a[i]=(uint8_t)(pair/60u);b[i]=(uint8_t)(pair%60u);
        c[i]=0;ci[i]=(uint8_t)((i/3600u)&1u);
    }
    reference(a,b,c,ci,want,wc,n,1u);
    assert(s60_engine_execute_kernel(e,S60_KERNEL_ARM64_SIX_PLANE_CHAIN,
                                     a,b,c,ci,got,gc,n,1u,0u)==S60_KERNEL_ARM64_SIX_PLANE_CHAIN);
    for(size_t i=0;i<n;++i)assert(got[i]==want[i]&&gc[i]==wc[i]);
    free(a);free(b);free(c);free(ci);free(got);free(gc);free(want);free(wc);
}


static void test_rejections(S60Engine *e){
    uint8_t a[64]={0},b[64]={0},c[64]={0},ci[64]={0},out[64],co[64];
    S60Workload mismatch={S60_ARCH_UNKNOWN,63u,1u,0u,0u,0u};
    assert(s60_engine_execute(e,&mismatch,a,b,c,ci,out,co,64u)==-1);
    assert(s60_engine_execute_kernel(e,(S60Kernel)99,a,b,c,ci,out,co,64u,1u,0u)==-1);
    assert(s60_engine_execute_kernel(e,S60_KERNEL_ARM64_SIX_PLANE_CHAIN,
                                     a,b,c,ci,out,co,63u,1u,0u)==-1);
}

int main(void){
    S60Engine *e=s60_engine_create(4u<<20);assert(e);
    S60Workload w={S60_ARCH_UNKNOWN,257u,7u,32u<<10,256u<<10,8u<<20};
    run_case(e,257u,w,S60_KERNEL_BINARY_FLAT);
    w=(S60Workload){S60_ARCH_X86_64,1u<<20,8u,48u<<10,1u<<20,32u<<20};
    run_case(e,1u<<20,w,S60_KERNEL_BINARY_CACHE_TILED);
    w=(S60Workload){S60_ARCH_X86_64,4u<<20,2u,48u<<10,1u<<20,32u<<20};
    run_case(e,4u<<20,w,S60_KERNEL_BINARY_CACHE_TILED);
    w=(S60Workload){S60_ARCH_ARM64,1u<<20,256u,64u<<10,1u<<20,128u<<20};
    run_case(e,1u<<20,w,S60_KERNEL_ARM64_SIX_PLANE_CHAIN);
    w=(S60Workload){S60_ARCH_ARM64,65535u,128u,64u<<10,1u<<20,128u<<20};
    run_case(e,65535u,w,S60_KERNEL_BINARY_FLAT);
    run_exhaustive_plane(e);
    test_rejections(e);
    s60_engine_destroy(e);
    puts("S60 execution engine: six automatic/forced execution cases plus invalid-input rejection passed, including exhaustive plane arithmetic");
    return 0;
}
