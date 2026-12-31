#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define REPS 5u

typedef struct {
    size_t n;
    uint8_t *a, *b, *c, *ci;
    uint8_t *s0, *c0, *s1, *c1;
} Work;

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
static uint8_t source(size_t i, uint32_t seed) {
    uint32_t x = (uint32_t)i + seed * 0x9e3779b9u;
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
    x *= 0x846ca68bu; x ^= x >> 16;
    return (uint8_t)x;
}
static int alloc_work(Work *w, size_t n) {
    memset(w, 0, sizeof(*w)); w->n = n;
    w->a=malloc(n); w->b=malloc(n); w->c=malloc(n); w->ci=malloc(n);
    w->s0=malloc(n); w->c0=malloc(n); w->s1=malloc(n); w->c1=malloc(n);
    return w->a&&w->b&&w->c&&w->ci&&w->s0&&w->c0&&w->s1&&w->c1;
}
static void free_work(Work *w) {
    free(w->a); free(w->b); free(w->c); free(w->ci);
    free(w->s0); free(w->c0); free(w->s1); free(w->c1);
    memset(w, 0, sizeof(*w));
}
static void init(Work *w) {
    for (size_t i=0;i<w->n;++i) {
        w->a[i]=(uint8_t)(source(i,31)%60u);
        w->b[i]=(uint8_t)(source(i,47)%60u);
        w->c[i]=(uint8_t)(source(i,73)%60u);
        w->ci[i]=(uint8_t)(source(i,59)&1u);
    }
}
/* Conventional binary-integer digit arithmetic; each stage writes a full array. */
static double full_array(Work *w, unsigned stages) {
    double t=now_s();
    uint8_t *cur_s=w->s0,*cur_c=w->c0,*next_s=w->s1,*next_c=w->c1;
    for (size_t i=0;i<w->n;++i) {
        unsigned v=(unsigned)w->a[i]+w->b[i]+w->ci[i];
        cur_s[i]=(uint8_t)(v%60u); cur_c[i]=(uint8_t)(v/60u);
    }
    for (unsigned st=1;st<stages;++st) {
        for (size_t i=0;i<w->n;++i) {
            unsigned v=(unsigned)cur_s[i]+w->c[i]+cur_c[i];
            next_s[i]=(uint8_t)(v%60u); next_c[i]=(uint8_t)(v/60u);
        }
        uint8_t *tmp=cur_s;cur_s=next_s;next_s=tmp;
        tmp=cur_c;cur_c=next_c;next_c=tmp;
    }
    if(cur_s!=w->s0) {
        memcpy(w->s0,cur_s,w->n);
        memcpy(w->c0,cur_c,w->n);
    }
    return now_s()-t;
}
/* Same stages, but process a cache-sized tile completely before advancing. */
static double tiled(Work *w, unsigned stages, size_t tile) {
    double t=now_s();
    for (size_t base=0;base<w->n;base+=tile) {
        size_t end=base+tile<w->n?base+tile:w->n;
        for (size_t i=base;i<end;++i) {
            unsigned v=(unsigned)w->a[i]+w->b[i]+w->ci[i];
            w->s0[i]=(uint8_t)(v%60u); w->c0[i]=(uint8_t)(v/60u);
        }
        uint8_t *cur_s=w->s0,*cur_c=w->c0,*next_s=w->s1,*next_c=w->c1;
        for (unsigned st=1;st<stages;++st) {
            for (size_t i=base;i<end;++i) {
                unsigned v=(unsigned)cur_s[i]+w->c[i]+cur_c[i];
                next_s[i]=(uint8_t)(v%60u); next_c[i]=(uint8_t)(v/60u);
            }
            uint8_t *tmp=cur_s;cur_s=next_s;next_s=tmp;
            tmp=cur_c;cur_c=next_c;next_c=tmp;
        }
        if(cur_s!=w->s0) {
            memcpy(w->s0+base,cur_s+base,end-base);
            memcpy(w->c0+base,cur_c+base,end-base);
        }
    }
    return now_s()-t;
}
static int verify(Work *w, unsigned stages, size_t tile) {
    (void)full_array(w,stages);
    for (size_t i=0;i<w->n;++i) {
        unsigned v=(unsigned)w->a[i]+w->b[i]+w->ci[i];
        uint8_t s=(uint8_t)(v%60u),c=(uint8_t)(v/60u);
        for (unsigned st=1;st<stages;++st) {
            v=(unsigned)s+w->c[i]+c; s=(uint8_t)(v%60u); c=(uint8_t)(v/60u);
        }
        if (w->s0[i]!=s||w->c0[i]!=c) return 0;
    }
    (void)tiled(w,stages,tile);
    for (size_t i=0;i<w->n;++i) {
        unsigned v=(unsigned)w->a[i]+w->b[i]+w->ci[i];
        uint8_t s=(uint8_t)(v%60u),c=(uint8_t)(v/60u);
        for (unsigned st=1;st<stages;++st) {
            v=(unsigned)s+w->c[i]+c; s=(uint8_t)(v%60u); c=(uint8_t)(v/60u);
        }
        if (w->s0[i]!=s||w->c0[i]!=c) return 0;
    }
    return 1;
}
static double median(double x[REPS]) {
    for(unsigned i=0;i<REPS;++i)for(unsigned j=i+1;j<REPS;++j)
        if(x[j]<x[i]){double t=x[i];x[i]=x[j];x[j]=t;}
    return x[REPS/2];
}
int main(void) {
    const size_t sizes[]={256u<<10,1u<<20,4u<<20,16u<<20,64u<<20};
    const size_t tiles[]={256u,1024u,4096u,16384u,65536u};
    const unsigned stages[]={2u,8u,32u};
    puts("{\"record\":\"x86_cache_header\",\"method\":\"full-array versus cache-tiled stage execution\",\"conversion_included\":true}");
    for(size_t si=0;si<sizeof(sizes)/sizeof(sizes[0]);++si) {
        Work w; if(!alloc_work(&w,sizes[si])){free_work(&w);return 2;} init(&w);
        for(size_t ti=0;ti<sizeof(tiles)/sizeof(tiles[0]);++ti) {
            for(size_t ki=0;ki<sizeof(stages)/sizeof(stages[0]);++ki) {
                double f[REPS],q[REPS]; unsigned st=stages[ki]; size_t tile=tiles[ti];
                if(!verify(&w,st,tile)){fprintf(stderr,"preflight mismatch\n");free_work(&w);return 3;}
                for(unsigned r=0;r<REPS;++r) {
                    f[r]=full_array(&w,st);
                    q[r]=tiled(&w,st,tile);
                    if(!verify(&w,st,tile)){fprintf(stderr,"mismatch n=%zu tile=%zu stages=%u\n",w.n,tile,st);free_work(&w);return 4;}
                }
                double fm=median(f),qm=median(q);
                printf("{\"record\":\"x86_cache_tile\",\"bytes_per_array\":%zu,\"tile_elements\":%zu,\"stages\":%u,\"binary_full_ns_per_digit\":%.4f,\"binary_tiled_ns_per_digit\":%.4f,\"full_over_tiled\":%.5f,\"correctness\":\"passed\"}\n",w.n,tile,st,fm*1e9/w.n,qm*1e9/w.n,fm/qm);
            }
        }
        free_work(&w);
    }
    puts("{\"record\":\"x86_cache_completion\",\"status\":\"passed\"}");
    return 0;
}
