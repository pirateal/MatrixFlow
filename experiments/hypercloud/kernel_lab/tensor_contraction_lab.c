#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/*
 * Exact integer contraction-order experiment:
 *   A[m,k] * B[k,n] * C[n,p]
 * Compare (A*B)*C against A*(B*C), with an independent direct reference.
 */
static double seconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}
static int64_t *matrix(size_t rows, size_t cols) {
    size_t bytes = rows * cols * sizeof(int64_t);
    size_t rounded = (bytes + 63u) & ~(size_t)63u;
    return (int64_t *)aligned_alloc(64u, rounded);
}
static void init(int64_t *x, size_t rows, size_t cols, unsigned seed) {
    for (size_t i=0; i<rows*cols; ++i)
        x[i] = (int64_t)((i*13u + (i>>2u)*7u + seed*11u) % 7u) - 3;
}
static void mm(const int64_t *a,const int64_t *b,int64_t *c,
               size_t m,size_t k,size_t n) {
    memset(c,0,m*n*sizeof(*c));
    for(size_t i=0;i<m;++i)
      for(size_t q=0;q<k;++q) {
        int64_t av=a[i*k+q];
        for(size_t j=0;j<n;++j) c[i*n+j]+=av*b[q*n+j];
      }
}
static void left_order(const int64_t *a,const int64_t *b,const int64_t *c,
                       int64_t *out,size_t m,size_t k,size_t n,size_t p) {
    int64_t *tmp=matrix(m,n);
    if(!tmp) exit(3);
    mm(a,b,tmp,m,k,n);
    mm(tmp,c,out,m,n,p);
    free(tmp);
}
static void right_order(const int64_t *a,const int64_t *b,const int64_t *c,
                        int64_t *out,size_t m,size_t k,size_t n,size_t p) {
    int64_t *tmp=matrix(k,p);
    if(!tmp) exit(3);
    mm(b,c,tmp,k,n,p);
    mm(a,tmp,out,m,k,p);
    free(tmp);
}
static void direct_reference(const int64_t *a,const int64_t *b,const int64_t *c,
                             int64_t *out,size_t m,size_t k,size_t n,size_t p) {
    for(size_t i=0;i<m;++i) for(size_t l=0;l<p;++l) {
        int64_t sum=0;
        for(size_t q=0;q<k;++q)
          for(size_t j=0;j<n;++j)
            sum += a[i*k+q]*b[q*n+j]*c[j*p+l];
        out[i*p+l]=sum;
    }
}
static uint64_t hash(const int64_t *x,size_t count) {
    uint64_t h=UINT64_C(1469598103934665603);
    for(size_t i=0;i<count;++i){h^=(uint64_t)x[i];h*=UINT64_C(1099511628211);}
    return h;
}
static double median_values(double *v,size_t count) {
    double sorted[9];
    for(size_t i=0;i<count;++i) sorted[i]=v[i];
    for(size_t i=1;i<count;++i) {
        double value=sorted[i]; size_t j=i;
        while(j>0 && sorted[j-1]>value){sorted[j]=sorted[j-1];--j;}
        sorted[j]=value;
    }
    return count%2u ? sorted[count/2u] :
           (sorted[count/2u-1u]+sorted[count/2u])*0.5;
}
int main(int argc,char **argv) {
    size_t m=64,k=16,n=64,p=16,repeats=3;
    if(argc==5||argc==6) {
        m=strtoull(argv[1],NULL,10); k=strtoull(argv[2],NULL,10);
        n=strtoull(argv[3],NULL,10); p=strtoull(argv[4],NULL,10);
        if(argc==6) repeats=strtoull(argv[5],NULL,10);
    } else if(argc!=1) {
        fprintf(stderr,"usage: %s [m k n p [repeats]]\n",argv[0]); return 2;
    }
    if(m<2||k<2||n<2||p<2||m>128||k>128||n>128||p>128||repeats<1||repeats>9) {
        fprintf(stderr,"dimensions must be 2..128 and repeats 1..9\n"); return 2;
    }
    int64_t *a=matrix(m,k),*b=matrix(k,n),*c=matrix(n,p);
    int64_t *ref=matrix(m,p),*l=matrix(m,p),*r=matrix(m,p);
    if(!a||!b||!c||!ref||!l||!r){fprintf(stderr,"allocation failed\n");return 3;}
    init(a,m,k,1); init(b,k,n,2); init(c,n,p,3);
    double t0=seconds(); direct_reference(a,b,c,ref,m,k,n,p);
    double direct_s=seconds()-t0;
    left_order(a,b,c,l,m,k,n,p); right_order(a,b,c,r,m,k,n,p);
    if(memcmp(ref,l,m*p*sizeof(*ref))||memcmp(ref,r,m*p*sizeof(*ref))) {
        fprintf(stderr,"contraction correctness mismatch\n"); return 4;
    }
    double lt[9],rt[9];
    for(size_t q=0;q<repeats;++q) {
        t0=seconds(); left_order(a,b,c,l,m,k,n,p); lt[q]=seconds()-t0;
        t0=seconds(); right_order(a,b,c,r,m,k,n,p); rt[q]=seconds()-t0;
        if(memcmp(l,r,m*p*sizeof(*l))) {fprintf(stderr,"order mismatch\n");return 5;}
    }
    double lm=median_values(lt,repeats),rm=median_values(rt,repeats);
    uint64_t left_ops=2u*m*k*n+2u*m*n*p;
    uint64_t right_ops=2u*k*n*p+2u*m*k*p;
    printf("{\"schema\":\"matrixflow-tensor-contraction-v1\",\"dims\":[%zu,%zu,%zu,%zu],"
           "\"repeats\":%zu,\"left_flops_estimate\":%" PRIu64 ","
           "\"right_flops_estimate\":%" PRIu64 ",\"direct_reference_seconds\":%.9f,"
           "\"left_median_seconds\":%.9f,\"right_median_seconds\":%.9f,"
           "\"selected_order\":\"%s\",\"checksum\":\"%016" PRIx64 "\",\"correct\":true}\n",
           m,k,n,p,repeats,left_ops,right_ops,direct_s,lm,rm,
           left_ops<=right_ops?"(A*B)*C":"A*(B*C)",hash(ref,m*p));
    free(a);free(b);free(c);free(ref);free(l);free(r);return 0;
}
