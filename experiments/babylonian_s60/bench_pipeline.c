#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LANES 64u
#if defined(S60_ARM_LONG_CHAIN) || defined(S60_X86_LONG_CHAIN)
#define REPS 3u
#else
#define REPS 5u
#endif

typedef struct { uint64_t *p[6]; } Planes6;
typedef struct {
    size_t n, words;
    uint8_t *a,*b,*c,*ci,*s1,*c1,*s2,*c2,*s3,*c3,*native_sum,*native_carry;
    uint8_t *final_sum,*final_carry;
    Planes6 pa,pb,pc,ps1,ps2,ps3;
    uint64_t *pci,*pc1,*pc2,*pc3;
    int native_stage1_ok;
} Pipeline;

static double now_seconds(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts);
    return (double)ts.tv_sec+(double)ts.tv_nsec*1e-9;
}
static uint8_t source_byte(size_t i,uint32_t seed) {
    uint32_t x=(uint32_t)i+seed*0x9e3779b9u;
    x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;x^=x>>16;
    return (uint8_t)x;
}
static void add64(const uint64_t a[6],const uint64_t b[6],uint64_t ci,
                  uint64_t out[6],uint64_t *co) {
    uint64_t raw[7],corrected[7],carry=ci;
    for(unsigned bit=0;bit<6;++bit) {
        uint64_t prop=a[bit]^b[bit];raw[bit]=prop^carry;
        carry=(a[bit]&b[bit])|(prop&carry);
    }
    raw[6]=carry;
    uint64_t overflow=raw[6]|(raw[5]&raw[4]&raw[3]&raw[2]);carry=0;
    for(unsigned bit=0;bit<7;++bit) {
        uint64_t cb=((68u>>bit)&1u)?UINT64_MAX:0,x=raw[bit];
        corrected[bit]=x^cb^carry;carry=(x&cb)|(x&carry)|(cb&carry);
    }
    for(unsigned bit=0;bit<6;++bit)out[bit]=(raw[bit]&~overflow)|(corrected[bit]&overflow);
    *co=overflow;
}
static void free_planes(Planes6 *p){for(unsigned b=0;b<6;++b)free(p->p[b]);}
static int alloc_planes(Planes6 *p,size_t words){
    for(unsigned b=0;b<6;++b){p->p[b]=calloc(words,sizeof(uint64_t));if(!p->p[b])return 0;}
    return 1;
}
static void free_all(Pipeline *p){
    free(p->a);free(p->b);free(p->c);free(p->ci);free(p->s1);free(p->c1);
    free(p->s2);free(p->c2);free(p->s3);free(p->c3);free(p->native_sum);free(p->native_carry);
    free_planes(&p->pa);free_planes(&p->pb);free_planes(&p->pc);
    free_planes(&p->ps1);free_planes(&p->ps2);free_planes(&p->ps3);
    free(p->pci);free(p->pc1);free(p->pc2);free(p->pc3);memset(p,0,sizeof(*p));
}
static int alloc_all(Pipeline *p,size_t n){
    memset(p,0,sizeof(*p));p->n=n;p->words=n/LANES;if(n%LANES)return 0;
    p->a=malloc(n);p->b=malloc(n);p->c=malloc(n);p->ci=malloc(n);
    p->s1=malloc(n);p->c1=malloc(n);p->s2=malloc(n);p->c2=malloc(n);
    p->s3=malloc(n);p->c3=malloc(n);p->native_sum=malloc(n);p->native_carry=malloc(n);
    if(!p->a||!p->b||!p->c||!p->ci||!p->s1||!p->c1||!p->s2||!p->c2||
       !p->s3||!p->c3||!p->native_sum||!p->native_carry)return 0;
    if(!alloc_planes(&p->pa,p->words)||!alloc_planes(&p->pb,p->words)||
       !alloc_planes(&p->pc,p->words)||!alloc_planes(&p->ps1,p->words)||
       !alloc_planes(&p->ps2,p->words)||!alloc_planes(&p->ps3,p->words))return 0;
    p->pci=calloc(p->words,sizeof(uint64_t));p->pc1=calloc(p->words,sizeof(uint64_t));
    p->pc2=calloc(p->words,sizeof(uint64_t));p->pc3=calloc(p->words,sizeof(uint64_t));
    return p->pci&&p->pc1&&p->pc2&&p->pc3;
}
static void init_inputs(Pipeline *p){
    for(size_t i=0;i<p->n;++i){
        p->a[i]=(uint8_t)(source_byte(i,31)%60);p->b[i]=(uint8_t)(source_byte(i,47)%60);
        p->c[i]=(uint8_t)(source_byte(i,73)%60);p->ci[i]=(uint8_t)(source_byte(i,59)&1u);
    }
}
static double scalar_pipeline(Pipeline *p,unsigned stages){
    double t=now_seconds();
    for(size_t i=0;i<p->n;++i){
        unsigned x=(unsigned)p->a[i]+p->b[i]+p->ci[i];
        p->s1[i]=(uint8_t)(x%60u);p->c1[i]=(uint8_t)(x/60u);
    }
    uint8_t *cur_s=p->s1,*cur_c=p->c1,*next_s=p->s2,*next_c=p->c2,*spare_s=p->s3,*spare_c=p->c3;
    for(unsigned stage=1;stage<stages;++stage){
        for(size_t i=0;i<p->n;++i){
            unsigned x=(unsigned)cur_s[i]+p->c[i]+cur_c[i];
            next_s[i]=(uint8_t)(x%60u);next_c[i]=(uint8_t)(x/60u);
        }
        uint8_t *tmp_s=cur_s,*tmp_c=cur_c;cur_s=next_s;cur_c=next_c;
        next_s=spare_s;next_c=spare_c;spare_s=tmp_s;spare_c=tmp_c;
    }
    p->final_sum=cur_s;p->final_carry=cur_c;
    return now_seconds()-t;
}
static void transpose_inputs(Pipeline *p){
    for(size_t w=0;w<p->words;++w){
        uint64_t ap[6]={0},bp[6]={0},cp[6]={0},ci=0;
        for(unsigned lane=0;lane<LANES;++lane){
            size_t i=w*LANES+lane;ci|=(uint64_t)p->ci[i]<<lane;
            for(unsigned bit=0;bit<6;++bit){
                ap[bit]|=(uint64_t)((p->a[i]>>bit)&1u)<<lane;
                bp[bit]|=(uint64_t)((p->b[i]>>bit)&1u)<<lane;
                cp[bit]|=(uint64_t)((p->c[i]>>bit)&1u)<<lane;
            }
        }
        for(unsigned bit=0;bit<6;++bit){p->pa.p[bit][w]=ap[bit];p->pb.p[bit][w]=bp[bit];p->pc.p[bit][w]=cp[bit];}
        p->pci[w]=ci;
    }
}
static int check_first_stage(Pipeline *p){
    for(size_t w=0;w<p->words;++w)for(unsigned lane=0;lane<LANES;++lane){
        size_t i=w*LANES+lane;uint8_t s=0;
        for(unsigned bit=0;bit<6;++bit)s|=(uint8_t)(((p->ps1.p[bit][w]>>lane)&1u)<<bit);
        unsigned x=(unsigned)p->a[i]+p->b[i]+p->ci[i];
        if(s!=x%60u||((p->pc1[w]>>lane)&1u)!=x/60u)return 0;
    }
    return 1;
}
static void native_compute(Pipeline *p,unsigned stages){
    for(size_t w=0;w<p->words;++w){
        uint64_t a[6],b[6],out[6],carry;
        for(unsigned bit=0;bit<6;++bit){a[bit]=p->pa.p[bit][w];b[bit]=p->pb.p[bit][w];}
        add64(a,b,p->pci[w],out,&carry);
        for(unsigned bit=0;bit<6;++bit)p->ps1.p[bit][w]=out[bit];
        p->pc1[w]=carry;
    }
    /* Stage-1 correctness is preflighted outside the timed pipeline. */
    Planes6 *cur=&p->ps1,*next=&p->ps2,*spare=&p->ps3;
    uint64_t *carry_in=p->pc1,*carry_out=p->pc2,*carry_spare=p->pc3;
    for(unsigned stage=1;stage<stages;++stage){
        for(size_t w=0;w<p->words;++w){
            uint64_t a[6],b[6],out[6],carry;
            for(unsigned bit=0;bit<6;++bit){a[bit]=cur->p[bit][w];b[bit]=p->pc.p[bit][w];}
            add64(a,b,carry_in[w],out,&carry);
            for(unsigned bit=0;bit<6;++bit)next->p[bit][w]=out[bit];
            carry_out[w]=carry;
        }
        Planes6 *tmp=cur;cur=next;next=spare;spare=tmp;
        uint64_t *ct=carry_in;carry_in=carry_out;carry_out=carry_spare;carry_spare=ct;
    }
    for(size_t w=0;w<p->words;++w)for(unsigned lane=0;lane<LANES;++lane){
        size_t i=w*LANES+lane;uint8_t s=0;
        for(unsigned bit=0;bit<6;++bit)s|=(uint8_t)(((cur->p[bit][w]>>lane)&1u)<<bit);
        p->native_sum[i]=s;p->native_carry[i]=(uint8_t)((carry_in[w]>>lane)&1u);
    }
}
static int preflight_stage1(Pipeline *p){
    transpose_inputs(p);
    for(size_t w=0;w<p->words;++w){
        uint64_t a[6],b[6],out[6],carry;
        for(unsigned bit=0;bit<6;++bit){a[bit]=p->pa.p[bit][w];b[bit]=p->pb.p[bit][w];}
        add64(a,b,p->pci[w],out,&carry);
        for(unsigned bit=0;bit<6;++bit)p->ps1.p[bit][w]=out[bit];
        p->pc1[w]=carry;
    }
    p->native_stage1_ok=check_first_stage(p);
    return p->native_stage1_ok;
}
static double native_pipeline(Pipeline *p,unsigned stages){
    double t=now_seconds();transpose_inputs(p);native_compute(p,stages);
    return now_seconds()-t;
}
static int verify(Pipeline *p){
    if(!p->native_stage1_ok)return 0;
    for(size_t i=0;i<p->n;++i){
        if(p->native_sum[i]!=p->final_sum[i]||p->native_carry[i]!=p->final_carry[i])return 0;
    }
    return 1;
}
static double median(double *v){
    for(unsigned i=0;i<REPS;++i)for(unsigned j=i+1;j<REPS;++j)
        if(v[j]<v[i]){double t=v[i];v[i]=v[j];v[j]=t;}
    return v[REPS/2];
}
int main(void){
#if defined(S60_ARM_LONG_CHAIN)
    /* Keep the extended 256/512-stage ARM run bounded and cache-resident. */
    const size_t sizes[]={256u<<10,1u<<20};
    const unsigned stages[]={128,256,512};
#elif defined(S60_X86_LONG_CHAIN)
    /* Probe long chains beyond the tested 32 MiB x86 shared L3. */
    const size_t sizes[]={64u<<20,128u<<20};
    const unsigned stages[]={128,256,512};
#else
    const size_t sizes[]={256u<<10,1u<<20,4u<<20,16u<<20,64u<<20};
    const unsigned stages[]={2,4,8,16,32,64,128};
#endif
#if defined(S60_ARM_LONG_CHAIN)
    puts("{\"record\":\"pipeline_header\",\"profile\":\"arm-long-chain\",\"native_layout\":\"six-plane\",\"conversion_included\":true}");
#elif defined(S60_X86_LONG_CHAIN)
    puts("{\"record\":\"pipeline_header\",\"profile\":\"x86-large-working-set\",\"native_layout\":\"six-plane\",\"conversion_included\":true}");
#else
    puts("{\"record\":\"pipeline_header\",\"profile\":\"standard\",\"native_layout\":\"six-plane\",\"conversion_included\":true}");
#endif
    for(unsigned k=0;k<sizeof(sizes)/sizeof(sizes[0]);++k){
        Pipeline p;size_t n=sizes[k];
        if(!alloc_all(&p,n)){free_all(&p);fprintf(stderr,"allocation failure\\n");return 2;}
        init_inputs(&p);
        if(!preflight_stage1(&p)){fprintf(stderr,"stage-1 preflight failure\\n");free_all(&p);return 4;}
        for(unsigned si=0;si<sizeof(stages)/sizeof(stages[0]);++si){
            unsigned count=stages[si];double scalar[REPS],native[REPS];
            for(unsigned r=0;r<REPS;++r){
                scalar[r]=scalar_pipeline(&p,count);
                native[r]=native_pipeline(&p,count);
                if(!verify(&p)){fprintf(stderr,"pipeline mismatch n=%zu stages=%u\\n",n,count);free_all(&p);return 3;}
            }
            double sm=median(scalar),nm=median(native);
            printf("{\"record\":\"pipeline\",\"bytes_per_array\":%zu,\"stages\":%u,"
                   "\"scalar_ns_per_digit\":%.4f,\"native_end_to_end_ns_per_digit\":%.4f,"
                   "\"scalar_over_native\":%.5f,\"correctness\":\"passed\"}\n",
                   n,count,sm*1e9/n,nm*1e9/n,sm/nm);
        }
        free_all(&p);
    }
    puts("{\"record\":\"pipeline_completion\",\"status\":\"passed\"}");
    return 0;
}
