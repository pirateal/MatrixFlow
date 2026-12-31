#define _POSIX_C_SOURCE 200112L
#include "s60_engine.h"

#include <stdlib.h>
#include <string.h>

#define S60_LANES 64u
#define S60_PLANES 6u

struct S60Engine {
    size_t capacity;
    uint8_t *sum0, *carry0, *sum1, *carry1;
    size_t plane_words, plane_capacity_words;
    uint64_t *pa[S60_PLANES], *pb[S60_PLANES], *pc[S60_PLANES];
    uint64_t *ps0[S60_PLANES], *ps1[S60_PLANES];
    uint64_t *pci, *pco0, *pco1;
};

static void add_digit(unsigned a, unsigned b, unsigned ci,
                      uint8_t *sum, uint8_t *carry) {
    unsigned v = a + b + ci;
    *sum = (uint8_t)(v % 60u);
    *carry = (uint8_t)(v / 60u);
}

static void flat_kernel(S60Engine *e, const uint8_t *a, const uint8_t *b,
                        const uint8_t *c, const uint8_t *ci,
                        uint8_t *out_s, uint8_t *out_c,
                        size_t n, size_t stages) {
    uint8_t *cur_s=e->sum0, *cur_c=e->carry0;
    uint8_t *next_s=e->sum1, *next_c=e->carry1;
    for (size_t i=0;i<n;++i)
        add_digit(a[i],b[i],ci[i],&cur_s[i],&cur_c[i]);
    for (size_t st=1;st<stages;++st) {
        for (size_t i=0;i<n;++i)
            add_digit(cur_s[i],c[i],cur_c[i],&next_s[i],&next_c[i]);
        uint8_t *t=cur_s;cur_s=next_s;next_s=t;
        t=cur_c;cur_c=next_c;next_c=t;
    }
    memcpy(out_s,cur_s,n); memcpy(out_c,cur_c,n);
}

static void tiled_kernel(S60Engine *e, const uint8_t *a, const uint8_t *b,
                         const uint8_t *c, const uint8_t *ci,
                         uint8_t *out_s, uint8_t *out_c,
                         size_t n, size_t stages, size_t tile) {
    if (!tile) tile=4096u;
    for (size_t base=0;base<n;base+=tile) {
        size_t end=base+tile<n?base+tile:n;
        uint8_t *cur_s=e->sum0, *cur_c=e->carry0;
        uint8_t *next_s=e->sum1, *next_c=e->carry1;
        for (size_t i=base;i<end;++i)
            add_digit(a[i],b[i],ci[i],&cur_s[i],&cur_c[i]);
        for (size_t st=1;st<stages;++st) {
            for (size_t i=base;i<end;++i)
                add_digit(cur_s[i],c[i],cur_c[i],&next_s[i],&next_c[i]);
            uint8_t *t=cur_s;cur_s=next_s;next_s=t;
            t=cur_c;cur_c=next_c;next_c=t;
        }
        memcpy(out_s+base,cur_s+base,end-base);
        memcpy(out_c+base,cur_c+base,end-base);
    }
}

static void add_planes(const uint64_t a[6], const uint64_t b[6],
                       uint64_t ci, uint64_t out[6], uint64_t *co) {
    uint64_t raw[7], corrected[7], carry=ci;
    for (unsigned bit=0;bit<6;++bit) {
        uint64_t prop=a[bit]^b[bit];
        raw[bit]=prop^carry;
        carry=(a[bit]&b[bit])|(prop&carry);
    }
    raw[6]=carry;
    uint64_t overflow=raw[6]|(raw[5]&raw[4]&raw[3]&raw[2]);
    carry=0;
    for (unsigned bit=0;bit<7;++bit) {
        uint64_t cb=((68u>>bit)&1u)?UINT64_MAX:0u, x=raw[bit];
        corrected[bit]=x^cb^carry;
        carry=(x&cb)|(x&carry)|(cb&carry);
    }
    for (unsigned bit=0;bit<6;++bit)
        out[bit]=(raw[bit]&~overflow)|(corrected[bit]&overflow);
    *co=overflow;
}

static void transpose_inputs(S60Engine *e,const uint8_t *a,const uint8_t *b,
                             const uint8_t *c,const uint8_t *ci,size_t n) {
    for(size_t w=0;w<e->plane_words;++w) {
        uint64_t ap[6]={0},bp[6]={0},cp[6]={0},carry=0;
        for(unsigned lane=0;lane<64;++lane) {
            size_t i=w*64u+lane;
            carry|=(uint64_t)(ci[i]&1u)<<lane;
            for(unsigned bit=0;bit<6;++bit) {
                ap[bit]|=(uint64_t)((a[i]>>bit)&1u)<<lane;
                bp[bit]|=(uint64_t)((b[i]>>bit)&1u)<<lane;
                cp[bit]|=(uint64_t)((c[i]>>bit)&1u)<<lane;
            }
        }
        for(unsigned bit=0;bit<6;++bit) {
            e->pa[bit][w]=ap[bit];e->pb[bit][w]=bp[bit];e->pc[bit][w]=cp[bit];
        }
        e->pci[w]=carry;
    }
    (void)n;
}

static void planes_kernel(S60Engine *e,const uint8_t *a,const uint8_t *b,
                          const uint8_t *c,const uint8_t *ci,
                          uint8_t *out_s,uint8_t *out_c,
                          size_t n,size_t stages) {
    transpose_inputs(e,a,b,c,ci,n);
    uint64_t *carry_in=e->pco0,*carry_out=e->pco1;
    uint64_t *cur[S60_PLANES],*next[S60_PLANES];
    for(unsigned bit=0;bit<6;++bit) {
        cur[bit]=e->ps0[bit];next[bit]=e->ps1[bit];
    }
    for(size_t w=0;w<e->plane_words;++w) {
        uint64_t av[6],bv[6],ov[6],co;
        for(unsigned bit=0;bit<6;++bit){av[bit]=e->pa[bit][w];bv[bit]=e->pb[bit][w];}
        add_planes(av,bv,e->pci[w],ov,&co);
        for(unsigned bit=0;bit<6;++bit)cur[bit][w]=ov[bit];
        carry_in[w]=co;
    }
    for(size_t st=1;st<stages;++st) {
        for(size_t w=0;w<e->plane_words;++w) {
            uint64_t av[6],bv[6],ov[6],co;
            for(unsigned bit=0;bit<6;++bit){av[bit]=cur[bit][w];bv[bit]=e->pc[bit][w];}
            add_planes(av,bv,carry_in[w],ov,&co);
            for(unsigned bit=0;bit<6;++bit)next[bit][w]=ov[bit];
            carry_out[w]=co;
        }
        for(unsigned bit=0;bit<6;++bit) {
            uint64_t *t=cur[bit];cur[bit]=next[bit];next[bit]=t;
        }
        uint64_t *ct=carry_in;carry_in=carry_out;carry_out=ct;
    }
    for(size_t w=0;w<e->plane_words;++w) for(unsigned lane=0;lane<64;++lane) {
        uint8_t value=0;
        for(unsigned bit=0;bit<6;++bit)
            value|=(uint8_t)(((cur[bit][w]>>lane)&1u)<<bit);
        out_s[w*64u+lane]=value;
        out_c[w*64u+lane]=(uint8_t)((carry_in[w]>>lane)&1u);
    }
}

S60Engine *s60_engine_create(size_t max_digits) {
    if(!max_digits) return NULL;
    S60Engine *e=(S60Engine *)calloc(1,sizeof(*e));
    if(!e)return NULL;
    e->capacity=max_digits;
    e->sum0=(uint8_t *)malloc(max_digits);e->carry0=(uint8_t *)malloc(max_digits);
    e->sum1=(uint8_t *)malloc(max_digits);e->carry1=(uint8_t *)malloc(max_digits);
    if(!e->sum0||!e->carry0||!e->sum1||!e->carry1) {s60_engine_destroy(e);return NULL;}
    e->plane_capacity_words=max_digits/64u;
    if(e->plane_capacity_words) {
        for(unsigned bit=0;bit<6;++bit) {
            e->pa[bit]=(uint64_t *)calloc(e->plane_capacity_words,sizeof(uint64_t));
            e->pb[bit]=(uint64_t *)calloc(e->plane_capacity_words,sizeof(uint64_t));
            e->pc[bit]=(uint64_t *)calloc(e->plane_capacity_words,sizeof(uint64_t));
            e->ps0[bit]=(uint64_t *)calloc(e->plane_capacity_words,sizeof(uint64_t));
            e->ps1[bit]=(uint64_t *)calloc(e->plane_capacity_words,sizeof(uint64_t));
            if(!e->pa[bit]||!e->pb[bit]||!e->pc[bit]||!e->ps0[bit]||!e->ps1[bit]) {
                s60_engine_destroy(e);return NULL;
            }
        }
        e->pci=(uint64_t *)calloc(e->plane_capacity_words,sizeof(uint64_t));
        e->pco0=(uint64_t *)calloc(e->plane_capacity_words,sizeof(uint64_t));
        e->pco1=(uint64_t *)calloc(e->plane_capacity_words,sizeof(uint64_t));
        if(!e->pci||!e->pco0||!e->pco1){s60_engine_destroy(e);return NULL;}
    }
    return e;
}

void s60_engine_destroy(S60Engine *e) {
    if(!e)return;
    free(e->sum0);free(e->carry0);free(e->sum1);free(e->carry1);
    for(unsigned bit=0;bit<6;++bit) {
        free(e->pa[bit]);free(e->pb[bit]);free(e->pc[bit]);
        free(e->ps0[bit]);free(e->ps1[bit]);
    }
    free(e->pci);free(e->pco0);free(e->pco1);free(e);
}

int s60_engine_execute_kernel(S60Engine *e,S60Kernel kernel,
                              const uint8_t *a,const uint8_t *b,const uint8_t *c,
                              const uint8_t *ci,uint8_t *out_s,uint8_t *out_c,
                              size_t n,size_t stages,size_t tile) {
    if(!e||!a||!b||!c||!ci||!out_s||!out_c||n==0||n>e->capacity||stages==0)
        return -1;
    if(kernel==S60_KERNEL_ARM64_SIX_PLANE_CHAIN) {
        if((n%64u)!=0u||e->plane_capacity_words<n/64u)return -1;
        e->plane_words=n/64u;
        planes_kernel(e,a,b,c,ci,out_s,out_c,n,stages);
    } else if(kernel==S60_KERNEL_BINARY_CACHE_TILED) {
        tiled_kernel(e,a,b,c,ci,out_s,out_c,n,stages,tile);
    } else if(kernel==S60_KERNEL_BINARY_FLAT) {
        flat_kernel(e,a,b,c,ci,out_s,out_c,n,stages);
    } else return -1;
    return (int)kernel;
}

int s60_engine_execute(S60Engine *e,const S60Workload *w,
                       const uint8_t *a,const uint8_t *b,const uint8_t *c,
                       const uint8_t *ci,uint8_t *out_s,uint8_t *out_c,size_t n) {
    if(!e||!w||w->working_set_bytes!=n||w->chain_stages==0)return -1;
    S60ExecutionPlan plan=s60_select_execution_plan(w);
    S60Kernel kernel=plan.kernel;
    if(kernel==S60_KERNEL_ARM64_SIX_PLANE_CHAIN && (n%64u)!=0u)
        kernel=S60_KERNEL_BINARY_FLAT;
    return s60_engine_execute_kernel(e,kernel,a,b,c,ci,out_s,out_c,n,
                                     w->chain_stages,plan.tile_elements);
}
