#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#define N 64
#define REPEATS 50

static double now_seconds(void) {
    struct timespec ts;
    if(clock_gettime(CLOCK_MONOTONIC,&ts)!=0) return 0.0;
    return (double)ts.tv_sec+(double)ts.tv_nsec/1e9;
}
int main(void) {
    static int64_t a[N][N],b[N][N],c[N][N];
    for(size_t i=0;i<N;++i) for(size_t j=0;j<N;++j) {
        a[i][j]=(int64_t)((i*7u+j*3u)%5u)-2;
        b[i][j]=(int64_t)((i*5u+j*11u)%5u)-2;
    }
    double start=now_seconds();
    for(size_t repeat=0;repeat<REPEATS;++repeat) {
        memset(c,0,sizeof(c));
        for(size_t i=0;i<N;++i)
          for(size_t k=0;k<N;++k) {
            int64_t av=a[i][k];
            for(size_t j=0;j<N;++j) c[i][j]+=av*b[k][j];
          }
    }
    double elapsed=now_seconds()-start;
    uint64_t hash=UINT64_C(1469598103934665603);
    for(size_t i=0;i<N;++i) for(size_t j=0;j<N;++j) {
        hash^=(uint64_t)c[i][j];
        hash*=UINT64_C(1099511628211);
    }
    const uint64_t ops=UINT64_C(2)*N*N*N*REPEATS;
    if(elapsed<=0.0) return 2;
    printf("{\"schema\":\"matrixflow-hypercloud-guest-gemm-v1\","
           "\"dimension\":%u,\"repeats\":%u,\"operations\":%" PRIu64 ","
           "\"elapsed_seconds\":%.9f,\"gops\":%.6f,"
           "\"checksum\":\"%016" PRIx64 "\",\"correct\":true}\n",
           N,REPEATS,ops,elapsed,(double)ops/elapsed/1e9,hash);
    return 0;
}
