#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int8_t fp4_get(const uint8_t *p, size_t i) {
  uint8_t n = (i & 1) ? (p[i >> 1] >> 4) : (p[i >> 1] & 15);
  return (int8_t)(n >= 8 ? (int)n - 16 : n);
}
static void fp4_set(uint8_t *p, size_t i, int8_t v) {
  uint8_t n = (uint8_t)v & 15;
  if (i & 1) p[i >> 1] = (uint8_t)((p[i >> 1] & 15) | (n << 4));
  else p[i >> 1] = (uint8_t)((p[i >> 1] & 240) | n);
}
static uint32_t rng = 0x12345678u;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }

static void matmul_ref(const int8_t *a, const int8_t *b, int32_t *c, int n) {
  for (int i=0;i<n;i++) for (int j=0;j<n;j++) {
    int32_t s=0; for (int k=0;k<n;k++) s += (int32_t)a[i*n+k] * b[k*n+j];
    c[i*n+j]=s;
  }
}
static void matmul_blocked(const int8_t *a, const int8_t *b, int32_t *c, int n, int tile) {
  memset(c,0,(size_t)n*n*sizeof(*c));
  for (int ii=0;ii<n;ii+=tile) for (int kk=0;kk<n;kk+=tile) for (int jj=0;jj<n;jj+=tile) {
    int im=ii+tile<n?ii+tile:n, km=kk+tile<n?kk+tile:n, jm=jj+tile<n?jj+tile:n;
    for (int i=ii;i<im;i++) for (int k=kk;k<km;k++) {
      int32_t av=a[i*n+k];
      for (int j=jj;j<jm;j++) c[i*n+j] += av * b[k*n+j];
    }
  }
}
static int equal(const int32_t *a,const int32_t *b,size_t n) {
  for(size_t i=0;i<n;i++) { if(a[i]!=b[i]) return 0; }
  return 1;
}
static double bench_matmul(const int8_t *a,const int8_t *b,int32_t *c,int n,int tile,int blocked) {
  double best=1e9;
  for(int r=0;r<3;r++){ double t=now_s(); if(blocked) matmul_blocked(a,b,c,n,tile); else matmul_ref(a,b,c,n); double d=now_s()-t; if(d<best)best=d; }
  return best;
}
int main(void) {
  puts("test,size,tile,working_set_bytes,reference_ms,optimized_ms,speedup,correct");
  for(int n=64;n<=256;n*=2) {
    size_t nn=(size_t)n*n;
    int8_t *a=malloc(nn),*b=malloc(nn); int32_t *ref=malloc(nn*sizeof(int32_t)),*opt=malloc(nn*sizeof(int32_t));
    if(!a||!b||!ref||!opt)return 2;
    for(size_t i=0;i<nn;i++){a[i]=(int8_t)((int)(rnd()%15)-7);b[i]=(int8_t)((int)(rnd()%15)-7);}
    double tr=bench_matmul(a,b,ref,n,0,0);
    for(int tile=8;tile<=32;tile*=2) {
      double tb=bench_matmul(a,b,opt,n,tile,1);
      int ok=equal(ref,opt,nn);
      printf("int8_matmul,%d,%d,%zu,%.3f,%.3f,%.3f,%s\n",n,tile,nn*2+nn*4,tr*1000,tb*1000,tr/tb,ok?"PASS":"FAIL");
      if(!ok)return 3;
    }
    free(a);free(b);free(ref);free(opt);
  }
  // FP4 packed matrix-vector multiply: compare against unpacked signed-int8 reference.
  for(int rows=256;rows<=4096;rows*=4) {
    const int cols=256; size_t count=(size_t)rows*cols;
    uint8_t *packed=calloc((count+1)/2,1); int8_t *unpacked=malloc(count),*x=malloc(cols);
    int32_t *yr=malloc((size_t)rows*sizeof(int32_t)),*yp=malloc((size_t)rows*sizeof(int32_t));
    if(!packed||!unpacked||!x||!yr||!yp)return 4;
    for(size_t i=0;i<count;i++){int8_t v=(int8_t)((int)(rnd()%16)-8);unpacked[i]=v;fp4_set(packed,i,v);}
    for(int j=0;j<cols;j++)x[j]=(int8_t)((int)(rnd()%15)-7);
    double t=now_s();
    for(int r=0;r<5;r++)for(int i=0;i<rows;i++){int32_t s=0;for(int j=0;j<cols;j++)s+=(int32_t)unpacked[(size_t)i*cols+j]*x[j];yr[i]=s;}
    double ref_t=(now_s()-t)/5.0;
    t=now_s();
    for(int r=0;r<5;r++)for(int i=0;i<rows;i++){int32_t s=0;size_t base=(size_t)i*cols;for(int j=0;j<cols;j++)s+=(int32_t)fp4_get(packed,base+j)*x[j];yp[i]=s;}
    double opt_t=(now_s()-t)/5.0;
    int ok=equal(yr,yp,(size_t)rows);
    printf("fp4_matvec,%d,packed,%.0f,%.3f,%.3f,%.3f,%s\n",rows,(double)((count+1)/2+cols),ref_t*1000,opt_t*1000,ref_t/opt_t,ok?"PASS":"FAIL");
    if(!ok)return 5;
    free(packed);free(unpacked);free(x);free(yr);free(yp);
  }
  return 0;
}