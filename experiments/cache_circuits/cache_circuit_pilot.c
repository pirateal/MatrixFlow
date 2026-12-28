#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include <sys/resource.h>

static volatile uint64_t sink;
static double now_ns(clockid_t id) {
    struct timespec t; if (clock_gettime(id,&t)) return 0;
    return (double)t.tv_sec*1e9+(double)t.tv_nsec;
}
static void report(const char *name, const char *mode, uint64_t ops, double wall, double cpu, uint64_t checksum) {
    printf("{\"circuit\":\"%s\",\"mode\":\"%s\",\"operations\":%llu,\"wall_ns\":%.0f,\"cpu_ns\":%.0f,\"ops_per_second\":%.3f,\"ops_per_cpu_second\":%.3f,\"checksum\":\"%016llx\"}\n",
      name,mode,(unsigned long long)ops,wall,cpu,ops/(wall/1e9),ops/(cpu/1e9),(unsigned long long)checksum);
}
static uint8_t fp4_lut[16][16];
static void run_alu(void) {
    uint8_t a[1<<16],b[1<<16]; uint64_t sum=0; const uint64_t rounds=512, n=1<<16;
    for(int x=0;x<16;x++) for(int y=0;y<16;y++) fp4_lut[x][y]=(uint8_t)((x+y+((x^y)>>1))&15);
    for(uint32_t i=0;i<n;i++){a[i]=(uint8_t)(i&15);b[i]=(uint8_t)((i>>4)&15);}
    double w=now_ns(CLOCK_MONOTONIC),c=now_ns(CLOCK_PROCESS_CPUTIME_ID);
    for(uint64_t r=0;r<rounds;r++) for(uint32_t i=0;i<n;i++) sum+=fp4_lut[a[i]][b[i]];
    double cpu=now_ns(CLOCK_PROCESS_CPUTIME_ID)-c,wall=now_ns(CLOCK_MONOTONIC)-w;
    report("fp4_alu","matrixflow_lut",n*rounds,wall,cpu,sum); sink^=sum;
    sum=0;w=now_ns(CLOCK_MONOTONIC);c=now_ns(CLOCK_PROCESS_CPUTIME_ID);
    for(uint64_t r=0;r<rounds;r++) for(uint32_t i=0;i<n;i++){uint32_t x=a[i],y=b[i];sum+=(x+y+((x^y)>>1))&15;}
    cpu=now_ns(CLOCK_PROCESS_CPUTIME_ID)-c;wall=now_ns(CLOCK_MONOTONIC)-w;
    report("fp4_alu","scalar_reference",n*rounds,wall,cpu,sum);sink^=sum;
}
static int32_t ytab[3][256],utab[3][256],vtab[3][256];
static void run_video(void) {
    const uint32_t n=640*360, rounds=24; uint8_t *rgb=malloc((size_t)n*3); if(!rgb)exit(2);
    for(uint32_t i=0;i<n*3;i++)rgb[i]=(uint8_t)(i*37u+13u);
    const int cr[3]={77,150,29},cu[3]={-43,-85,128},cv[3]={128,-107,-21};
    for(int k=0;k<3;k++)for(int x=0;x<256;x++){ytab[k][x]=cr[k]*x;utab[k][x]=cu[k]*x;vtab[k][x]=cv[k]*x;}
    uint64_t sum=0;double w=now_ns(CLOCK_MONOTONIC),c=now_ns(CLOCK_PROCESS_CPUTIME_ID);
    for(uint32_t r=0;r<rounds;r++)for(uint32_t i=0;i<n;i++){uint8_t R=rgb[3*i],G=rgb[3*i+1],B=rgb[3*i+2];int Y=(ytab[0][R]+ytab[1][G]+ytab[2][B])>>8;int U=(utab[0][R]+utab[1][G]+utab[2][B]+32768)>>8;int V=(vtab[0][R]+vtab[1][G]+vtab[2][B]+32768)>>8;sum+=(uint8_t)Y+(uint8_t)U+(uint8_t)V;}
    double cpu=now_ns(CLOCK_PROCESS_CPUTIME_ID)-c,wall=now_ns(CLOCK_MONOTONIC)-w;
    report("video_rgb_to_yuv","matrixflow_contribution_lut", (uint64_t)n*rounds*3,wall,cpu,sum);sink^=sum;
    sum=0;w=now_ns(CLOCK_MONOTONIC);c=now_ns(CLOCK_PROCESS_CPUTIME_ID);
    for(uint32_t r=0;r<rounds;r++)for(uint32_t i=0;i<n;i++){int R=rgb[3*i],G=rgb[3*i+1],B=rgb[3*i+2];int Y=(77*R+150*G+29*B)>>8;int U=(-43*R-85*G+128*B+32768)>>8;int V=(128*R-107*G-21*B+32768)>>8;sum+=(uint8_t)Y+(uint8_t)U+(uint8_t)V;}
    cpu=now_ns(CLOCK_PROCESS_CPUTIME_ID)-c;wall=now_ns(CLOCK_MONOTONIC)-w;
    report("video_rgb_to_yuv","scalar_reference",(uint64_t)n*rounds*3,wall,cpu,sum);sink^=sum;free(rgb);
}
static int32_t atab[8][65536];
static void run_audio(void) {
    const uint32_t n=48000*4,rounds=12;int16_t *x=malloc((size_t)(n+8)*sizeof(int16_t));if(!x)exit(2);
    for(uint32_t i=0;i<n+8;i++)x[i]=(int16_t)((i*7919u)&65535u);
    const int coeff[8]={32,64,96,128,128,96,64,32};
    for(int k=0;k<8;k++)for(int v=0;v<65536;v++)atab[k][v]=coeff[k]*(int16_t)(uint16_t)v;
    uint64_t sum=0;double w=now_ns(CLOCK_MONOTONIC),c=now_ns(CLOCK_PROCESS_CPUTIME_ID);
    for(uint32_t r=0;r<rounds;r++)for(uint32_t i=0;i<n;i++){int32_t acc=0;for(int k=0;k<8;k++)acc+=atab[k][(uint16_t)x[i+k]];sum+=(uint32_t)(acc>>10);}
    double cpu=now_ns(CLOCK_PROCESS_CPUTIME_ID)-c,wall=now_ns(CLOCK_MONOTONIC)-w;
    report("audio_8tap_fir","matrixflow_product_lut",(uint64_t)n*rounds*8,wall,cpu,sum);sink^=sum;
    sum=0;w=now_ns(CLOCK_MONOTONIC);c=now_ns(CLOCK_PROCESS_CPUTIME_ID);
    for(uint32_t r=0;r<rounds;r++)for(uint32_t i=0;i<n;i++){int32_t acc=0;for(int k=0;k<8;k++)acc+=coeff[k]*x[i+k];sum+=(uint32_t)(acc>>10);}
    cpu=now_ns(CLOCK_PROCESS_CPUTIME_ID)-c;wall=now_ns(CLOCK_MONOTONIC)-w;
    report("audio_8tap_fir","scalar_reference",(uint64_t)n*rounds*8,wall,cpu,sum);sink^=sum;free(x);
}
int main(void) {
    printf("{\"schema\":\"matrixflow-cache-circuit-pilot-v1\",\"note\":\"CPU executes these kernels; LUT residency is not independent hardware execution\"}\n");
    run_alu();run_video();run_audio();
    fprintf(stderr,"checksum_guard=%llu\n",(unsigned long long)sink);
    return 0;
}