#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <inttypes.h>

#define REPEATS 3
#define MAX_TILE 16

typedef struct { const char *name; int mr, nr, kb; } candidate;
typedef struct { const char *name; int m, n, k; } shape;
static const candidate candidates[] = {
    {"scalar_ikj",0,0,0},
    {"pe_2x2_k64",2,2,64},
    {"pe_4x4_k64",4,4,64},
    {"pe_8x8_k64",8,8,64},
    {"pe_16x4_k64",16,4,64},
    {"pe_4x16_k64",4,16,64},
    {"pe_16x16_k64",16,16,64},
    {"pe_8x8_k256",8,8,256},
    {"pe_16x16_k256",16,16,256}
};
static const shape shapes[] = {
    {"decode_hidden",1,896,896},
    {"prefill16_hidden",16,896,896},
    {"prefill64_hidden",64,896,896},
    {"decode_qkv",1,2688,896},
    {"prefill16_qkv",16,2688,896},
    {"prefill64_qkv",64,2688,896},
    {"decode_ffn_up_gate",1,9728,896},
    {"prefill16_ffn_up_gate",16,9728,896},
    {"prefill64_ffn_up_gate",64,9728,896},
    {"decode_ffn_down",1,896,4864},
    {"prefill16_ffn_down",16,896,4864},
    {"prefill64_ffn_down",64,896,4864},
    {"attention_head_tile",64,64,64}
};
static double now_s(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t);
    return (double)t.tv_sec + (double)t.tv_nsec/1e9;
}
static uint32_t rng=0x4d464149u;
static uint32_t rnd(void) { rng^=rng<<13; rng^=rng>>17; rng^=rng<<5; return rng; }
static uint64_t checksum(const int32_t *p,size_t n) {
    uint64_t h=1469598103934665603ULL;
    for(size_t i=0;i<n;i++){h^=(uint32_t)p[i];h*=1099511628211ULL;}
    return h;
}
static void scalar_ikj(const int8_t *a,const int8_t *b,int32_t *c,int m,int n,int k) {
    memset(c,0,(size_t)m*n*sizeof(*c));
    for(int i=0;i<m;i++) for(int x=0;x<k;x++) {
        int32_t av=a[(size_t)i*k+x];
        for(int j=0;j<n;j++) c[(size_t)i*n+j]+=av*b[(size_t)x*n+j];
    }
}
static void pe_tile(const int8_t *a,const int8_t *b,int32_t *c,
                    int m,int n,int k,int mr,int nr,int kb) {
    memset(c,0,(size_t)m*n*sizeof(*c));
    for(int ii=0;ii<m;ii+=mr) for(int jj=0;jj<n;jj+=nr) {
        int32_t acc[MAX_TILE][MAX_TILE]={{0}};
        for(int kk=0;kk<k;kk+=kb) {
            int kend=kk+kb<k?kk+kb:k;
            for(int x=kk;x<kend;x++) {
                int32_t av[MAX_TILE]={0};
                for(int r=0;r<mr && ii+r<m;r++) av[r]=a[(size_t)(ii+r)*k+x];
                for(int r=0;r<mr && ii+r<m;r++)
                    for(int q=0;q<nr && jj+q<n;q++)
                        acc[r][q]+=av[r]*b[(size_t)x*n+jj+q];
            }
        }
        for(int r=0;r<mr && ii+r<m;r++)
            for(int q=0;q<nr && jj+q<n;q++) c[(size_t)(ii+r)*n+jj+q]=acc[r][q];
    }
}
int main(void) {
    const size_t ns=sizeof(shapes)/sizeof(shapes[0]);
    const size_t nc=sizeof(candidates)/sizeof(candidates[0]);
    printf("{\"schema\":\"matrixflow-adaptive-array-v1\",\"arithmetic\":\"int8_x_int8_accumulate_int32\",\"repeats\":%d,\"model_shape_basis\":\"Qwen2.5-0.5B-like hidden=896 intermediate=4864; QKV=3xhidden; gate+up=2xintermediate\",\"results\":[",REPEATS);
    for(size_t si=0;si<ns;si++) {
        shape s=shapes[si]; size_t ac=(size_t)s.m*s.k,bc=(size_t)s.k*s.n,cc=(size_t)s.m*s.n;
        int8_t *a=malloc(ac),*b=malloc(bc); int32_t *ref=malloc(cc*sizeof(*ref)),*out=malloc(cc*sizeof(*out));
        if(!a||!b||!ref||!out){fprintf(stderr,"allocation failed for %s\n",s.name);return 2;}
        for(size_t i=0;i<ac;i++)a[i]=(int8_t)((int)(rnd()%7)-3);
        for(size_t i=0;i<bc;i++)b[i]=(int8_t)((int)(rnd()%7)-3);
        scalar_ikj(a,b,ref,s.m,s.n,s.k); uint64_t expected=checksum(ref,cc);
        if(si)printf(",");
        printf("{\"shape\":\"%s\",\"m\":%d,\"n\":%d,\"k\":%d,\"working_set_bytes\":%zu,\"candidates\":[",
               s.name,s.m,s.n,s.k,ac+bc+cc*sizeof(int32_t));
        for(size_t ci=0;ci<nc;ci++) {
            candidate d=candidates[ci]; double times[REPEATS]; uint64_t got=0;
            for(int rep=0;rep<REPEATS;rep++) {
                double t=now_s();
                if(ci==0) scalar_ikj(a,b,out,s.m,s.n,s.k);
                else pe_tile(a,b,out,s.m,s.n,s.k,d.mr,d.nr,d.kb);
                times[rep]=(now_s()-t)*1000.0; got=checksum(out,cc);
            }
            if(got!=expected){fprintf(stderr,"mismatch shape=%s candidate=%s\n",s.name,d.name);return 3;}
            for(int x=0;x<REPEATS;x++)for(int y=x+1;y<REPEATS;y++)if(times[y]<times[x]){double z=times[x];times[x]=times[y];times[y]=z;}
            if(ci)printf(",");
            printf("{\"name\":\"%s\",\"median_ms\":%.6f,\"gops\":%.6f,\"checksum\":\"%016" PRIx64 "\"}",
                   d.name,times[1],(2.0*s.m*s.n*s.k)/(times[1]*1e6),got);
        }
        printf("]}"); free(a);free(b);free(ref);free(out);
    }
    printf("]}\n"); return 0;
}
