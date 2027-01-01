#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <inttypes.h>

enum { K = 4096, ROWS = 2048, REPS = 8 };
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint32_t rng = 0x4d46504fu;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }
static int8_t unpack(const uint8_t *p, size_t i) {
    uint8_t v = (i & 1) ? (p[i >> 1] >> 4) : (p[i >> 1] & 15);
    return (int8_t)(v & 8 ? (int)v - 16 : v);
}
static uint64_t hash32(const int32_t *p, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i=0;i<n;i++) { h ^= (uint32_t)p[i]; h *= 1099511628211ULL; }
    return h;
}
static void direct_dot(const uint8_t *w, const int8_t *x, int32_t *y) {
    for (int r=0;r<ROWS;r++) {
        int32_t sum=0;
        const size_t base=(size_t)r*K;
        for (int k=0;k<K;k++) sum += (int32_t)unpack(w,base+k) * x[k];
        y[r]=sum;
    }
}
/* T-MAC-inspired bit-plane LUT: each four-weight group uses 16 subset sums
   of four activations. Signed INT4 is evaluated as +1,+2,+4,-8 planes. */
static void lut_dot(const uint8_t *w, const int8_t *x, int32_t *y) {
    int16_t *table = (int16_t*)malloc((size_t)(K/4)*16*sizeof(int16_t));
    if (!table) exit(3);
    for (int g=0;g<K/4;g++) {
        const int8_t *a=x+g*4;
        int16_t *t=table+(size_t)g*16;
        t[0]=0;
        for (int m=1;m<16;m++) {
            int b=__builtin_ctz((unsigned)m);
            t[m]=(int16_t)(t[m & (m-1)] + a[b]);
        }
    }
    for (int r=0;r<ROWS;r++) {
        int32_t sum=0;
        const size_t base=(size_t)r*K;
        for (int g=0;g<K/4;g++) {
            uint8_t q[4];
            for(int j=0;j<4;j++) {
                size_t i=base+(size_t)g*4+j;
                uint8_t v=(i&1)?(w[i>>1]>>4):(w[i>>1]&15);
                q[j]=v;
            }
            unsigned m0=((q[0]>>0)&1)|(((q[1]>>0)&1)<<1)|(((q[2]>>0)&1)<<2)|(((q[3]>>0)&1)<<3);
            unsigned m1=((q[0]>>1)&1)|(((q[1]>>1)&1)<<1)|(((q[2]>>1)&1)<<2)|(((q[3]>>1)&1)<<3);
            unsigned m2=((q[0]>>2)&1)|(((q[1]>>2)&1)<<1)|(((q[2]>>2)&1)<<2)|(((q[3]>>2)&1)<<3);
            unsigned m3=((q[0]>>3)&1)|(((q[1]>>3)&1)<<1)|(((q[2]>>3)&1)<<2)|(((q[3]>>3)&1)<<3);
            const int16_t *t=table+(size_t)g*16;
            sum += (int32_t)t[m0] + 2*(int32_t)t[m1] + 4*(int32_t)t[m2] - 8*(int32_t)t[m3];
        }
        y[r]=sum;
    }
    free(table);
}
int main(void) {
    const size_t weights=(size_t)ROWS*K;
    uint8_t *w=(uint8_t*)malloc(weights/2);
    int8_t *x=(int8_t*)malloc(K);
    int32_t *a=(int32_t*)malloc((size_t)ROWS*sizeof(int32_t));
    int32_t *b=(int32_t*)malloc((size_t)ROWS*sizeof(int32_t));
    if(!w||!x||!a||!b) return 2;
    for(size_t i=0;i<weights/2;i++) w[i]=(uint8_t)rnd();
    for(int i=0;i<K;i++) x[i]=(int8_t)((int)(rnd()%31)-15);
    direct_dot(w,x,a); lut_dot(w,x,b);
    if(memcmp(a,b,(size_t)ROWS*sizeof(int32_t))!=0) {
        fprintf(stderr,"LUT correctness mismatch: direct=%016" PRIx64 " lut=%016" PRIx64 "\n",hash32(a,ROWS),hash32(b,ROWS));
        return 4;
    }
    double td=0,tl=0;
    for(int r=0;r<REPS;r++){ double t=now_s(); direct_dot(w,x,a); td+=now_s()-t; }
    for(int r=0;r<REPS;r++){ double t=now_s(); lut_dot(w,x,b); tl+=now_s()-t; }
    printf("{\"schema\":\"matrixflow-packed-int4-lut-v1\",\"rows\":%d,\"k\":%d,\"weight_bytes\":%zu,\"repeats\":%d,\"correct\":true,\"checksum\":\"%016" PRIx64 "\",\"direct_ms\":%.4f,\"lut_ms\":%.4f,\"lut_speedup\":%.4f}\n",
      ROWS,K,weights/2,REPS,hash32(a,ROWS),td*1000/REPS,tl*1000/REPS,td/tl);
    free(w); free(x); free(a); free(b); return 0;
}
