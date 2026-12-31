#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LANES 64u
#define REPS 5u

typedef struct { uint64_t *p[6]; } Planes6;
typedef struct {
    size_t n, words;
    uint8_t *a,*b,*c,*ci,*s1,*c1,*s2,*c2;
    Planes6 pa,pb,pc,ps1,ps2;
    uint64_t *pci,*pc1,*pc2;
    uint8_t *native_s2,*native_c2;
} Pipeline;

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return (double)ts.tv_sec+(double)ts.tv_nsec*1e-9;
}
static uint8_t source_byte(size_t i,uint32_t seed) {
    uint32_t x=(uint32_t)i+seed*0x9e3779b9u;
    x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; x^=x>>16;
    return (uint8_t)x;
}
static void add64(const uint64_t a[6],const uint64_t b[6],uint64_t ci,
                  uint64_t out[6],uint64_t *co) {
    uint64_t raw[7],corrected[7],carry=ci;
    for(unsigned bit=0;bit<6;++bit) {
        uint64_t prop=a[bit]^b[bit];
        raw[bit]=prop^carry;
        carry=(a[bit]&b[bit])|(prop&carry);
    }
    raw[6]=carry;
    uint64_t overflow=raw[6]|(raw[5]&raw[4]&raw[3]&raw[2]);
    carry=0;
    for(unsigned bit=0;bit<7;++bit) {
        uint64_t cb=((68u>>bit)&1u)?UINT64_MAX:0;
        uint64_t x=raw[bit];
        corrected[bit]=x^cb^carry;
        carry=(x&cb)|(x&carry)|(cb&carry);
    }
    for(unsigned bit=0;bit<6;++bit)
        out[bit]=(raw[bit]&~overflow)|(corrected[bit]&overflow);
    *co=overflow;
}
static void free_planes(Planes6 *p) {
    for(unsigned b=0;b<6;++b) free(p->p[b]);
}
static int alloc_planes(Planes6 *p,size_t words) {
    for(unsigned b=0;b<6;++b) {
        p->p[b]=(uint64_t*)calloc(words,sizeof(uint64_t));
        if(!p->p[b]) return 0;
    }
    return 1;
}
static void free_all(Pipeline *p) {
    free(p->a);free(p->b);free(p->c);free(p->ci);
    free(p->s1);free(p->c1);free(p->s2);free(p->c2);
    free_planes(&p->pa);free_planes(&p->pb);free_planes(&p->pc);
    free_planes(&p->ps1);free_planes(&p->ps2);
    free(p->pci);free(p->pc1);free(p->pc2);
    free(p->native_s2);free(p->native_c2);
    memset(p,0,sizeof(*p));
}
static int alloc_all(Pipeline *p,size_t n) {
    memset(p,0,sizeof(*p));p->n=n;p->words=n/LANES;
    if(n%LANES) return 0;
    p->a=malloc(n);p->b=malloc(n);p->c=malloc(n);p->ci=malloc(n);
    p->s1=malloc(n);p->c1=malloc(n);p->s2=malloc(n);p->c2=malloc(n);
    p->native_s2=malloc(n);p->native_c2=malloc(n);
    if(!p->a||!p->b||!p->c||!p->ci||!p->s1||!p->c1||!p->s2||!p->c2||
       !p->native_s2||!p->native_c2) return 0;
    if(!alloc_planes(&p->pa,p->words)||!alloc_planes(&p->pb,p->words)||
       !alloc_planes(&p->pc,p->words)||!alloc_planes(&p->ps1,p->words)||
       !alloc_planes(&p->ps2,p->words)) return 0;
    p->pci=calloc(p->words,sizeof(uint64_t));
    p->pc1=calloc(p->words,sizeof(uint64_t));
    p->pc2=calloc(p->words,sizeof(uint64_t));
    return p->pci&&p->pc1&&p->pc2;
}
static void init_inputs(Pipeline *p) {
    for(size_t i=0;i<p->n;++i) {
        p->a[i]=(uint8_t)(source_byte(i,31)%60);
        p->b[i]=(uint8_t)(source_byte(i,47)%60);
        p->c[i]=(uint8_t)(source_byte(i,73)%60);
        p->ci[i]=(uint8_t)(source_byte(i,59)&1u);
    }
}
static double scalar_pipeline(Pipeline *p) {
    double t=now_seconds();
    for(size_t i=0;i<p->n;++i) {
        unsigned x=(unsigned)p->a[i]+p->b[i]+p->ci[i];
        p->s1[i]=(uint8_t)(x%60u);p->c1[i]=(uint8_t)(x/60u);
        unsigned y=(unsigned)p->s1[i]+p->c[i]+p->c1[i];
        p->s2[i]=(uint8_t)(y%60u);p->c2[i]=(uint8_t)(y/60u);
    }
    return now_seconds()-t;
}
static void transpose_inputs(Pipeline *p) {
    for(size_t w=0;w<p->words;++w) {
        uint64_t ap[6]={0},bp[6]={0},cp[6]={0},ci=0;
        for(unsigned lane=0;lane<LANES;++lane) {
            size_t i=w*LANES+lane;
            ci|=(uint64_t)p->ci[i]<<lane;
            for(unsigned bit=0;bit<6;++bit) {
                ap[bit]|=(uint64_t)((p->a[i]>>bit)&1u)<<lane;
                bp[bit]|=(uint64_t)((p->b[i]>>bit)&1u)<<lane;
                cp[bit]|=(uint64_t)((p->c[i]>>bit)&1u)<<lane;
            }
        }
        for(unsigned bit=0;bit<6;++bit) {
            p->pa.p[bit][w]=ap[bit];p->pb.p[bit][w]=bp[bit];p->pc.p[bit][w]=cp[bit];
        }
        p->pci[w]=ci;
    }
}
static void native_compute(Pipeline *p) {
    for(size_t w=0;w<p->words;++w) {
        uint64_t a[6],b[6],c[6],s[6],out[6],co;
        for(unsigned bit=0;bit<6;++bit){a[bit]=p->pa.p[bit][w];b[bit]=p->pb.p[bit][w];}
        add64(a,b,p->pci[w],s,&co);
        for(unsigned bit=0;bit<6;++bit){p->ps1.p[bit][w]=s[bit];c[bit]=p->pc.p[bit][w];}
        p->pc1[w]=co;
        add64(s,c,co,out,&co);
        for(unsigned bit=0;bit<6;++bit)p->ps2.p[bit][w]=out[bit];
        p->pc2[w]=co;
    }
}
static void transpose_output(Pipeline *p) {
    for(size_t w=0;w<p->words;++w) for(unsigned lane=0;lane<LANES;++lane) {
        size_t i=w*LANES+lane;uint8_t sum=0;
        for(unsigned bit=0;bit<6;++bit)
            sum|=(uint8_t)(((p->ps2.p[bit][w]>>lane)&1u)<<bit);
        p->native_s2[i]=sum;
        p->native_c2[i]=(uint8_t)((p->pc2[w]>>lane)&1u);
    }
}
static double native_pipeline(Pipeline *p) {
    double t=now_seconds();
    transpose_inputs(p);
    native_compute(p);
    transpose_output(p);
    return now_seconds()-t;
}
static int verify(Pipeline *p) {
    for(size_t i=0;i<p->n;++i) {
        unsigned x=(unsigned)p->a[i]+p->b[i]+p->ci[i];
        if(p->s1[i]!=x%60u||p->c1[i]!=x/60u) return 0;
        size_t w=i/LANES; unsigned lane=(unsigned)(i%LANES);
        uint8_t native_s1=0;
        for(unsigned bit=0;bit<6;++bit)
            native_s1|=(uint8_t)(((p->ps1.p[bit][w]>>lane)&1u)<<bit);
        if(native_s1!=p->s1[i]||((p->pc1[w]>>lane)&1u)!=p->c1[i]) return 0;
        unsigned y=(unsigned)p->s1[i]+p->c[i]+p->c1[i];
        if(p->s2[i]!=y%60u||p->c2[i]!=y/60u) return 0;
        if(p->native_s2[i]!=p->s2[i]||p->native_c2[i]!=p->c2[i]) return 0;
    }
    return 1;
}
static double median(double *v) {
    for(unsigned i=0;i<REPS;++i)for(unsigned j=i+1;j<REPS;++j)
        if(v[j]<v[i]){double t=v[i];v[i]=v[j];v[j]=t;}
    return v[REPS/2];
}
int main(void) {
    const size_t sizes[]={256u<<10,1u<<20,4u<<20,16u<<20,64u<<20};
    puts("{\"record\":\"pipeline_header\",\"stages\":2,\"native_layout\":\"six-plane\",\"conversion_included\":true}");
    for(unsigned k=0;k<sizeof(sizes)/sizeof(sizes[0]);++k) {
        Pipeline p;size_t n=sizes[k];
        if(!alloc_all(&p,n)){free_all(&p);fprintf(stderr,"allocation failure\n");return 2;}
        init_inputs(&p);
        double scalar[REPS],native[REPS];
        scalar_pipeline(&p);
        for(unsigned r=0;r<REPS;++r) {
            scalar[r]=scalar_pipeline(&p);
            native[r]=native_pipeline(&p);
            if(!verify(&p)){fprintf(stderr,"pipeline mismatch at %zu\n",n);free_all(&p);return 3;}
        }
        double sm=median(scalar),nm=median(native);
        printf("{\"record\":\"pipeline\",\"bytes_per_array\":%zu,"
               "\"scalar_two_stage_ns_per_digit\":%.4f,"
               "\"native_two_stage_end_to_end_ns_per_digit\":%.4f,"
               "\"scalar_over_native\":%.5f,\"correctness\":\"passed\"}\n",
               n,sm*1e9/n,nm*1e9/n,sm/nm);
        free_all(&p);
    }
    puts("{\"record\":\"pipeline_completion\",\"status\":\"passed\"}");
    return 0;
}
