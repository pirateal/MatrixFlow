#define _POSIX_C_SOURCE 200809L
#include "matrixflow_fp4_kernels.h"
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef struct { uint8_t *v[9]; size_t count, side, cell; } Work;
static double seconds_now(void){struct timespec t;if(clock_gettime(CLOCK_MONOTONIC,&t))return 0;return t.tv_sec+t.tv_nsec/1e9;}
static uint8_t input(uint64_t i,uint32_t s){uint64_t x=i+UINT64_C(0x9e3779b97f4a7c15)*(s+1u);x^=x>>30;x*=UINT64_C(0xbf58476d1ce4e5b9);x^=x>>27;x*=UINT64_C(0x94d049bb133111eb);x^=x>>31;return (uint8_t)x;}
static size_t phys(size_t i,size_t side,size_t cell){if(!cell)return i;size_t y=i/side,x=i%side,g=side/cell,oy=y/cell,ox=x/cell,iy=y%cell,ix=x%cell;return ((oy*g+ox)*cell*cell)+iy*cell+ix;}
static void scalar(uint8_t a,uint8_t b,uint8_t *s,uint8_t *f){unsigned lo=(a&15u)+(b&15u),hi=(a>>4)+(b>>4);*s=(uint8_t)(((hi&15u)<<4)|(lo&15u));*f=(uint8_t)((lo>>4)|((hi>>4)<<1));}
static int alloc_work(Work *w,size_t n,size_t cell){memset(w,0,sizeof(*w));w->count=n;w->cell=cell;while((w->side+1u)<=n/(w->side+1u))++w->side;if(w->side*w->side!=n||(cell&&w->side%cell))return 0;for(unsigned i=0;i<9;++i){w->v[i]=aligned_alloc(64,n);if(!w->v[i])return 0;memset(w->v[i],0,n);}return 1;}
static void free_work(Work *w){for(unsigned i=0;i<9;++i)free(w->v[i]);}
static void init(Work *w,uint64_t start){for(size_t i=0;i<w->count;++i){size_t p=phys(i,w->side,w->cell);uint64_t q=start+i;for(uint32_t s=0;s<4;++s)w->v[s][p]=input(q,s);}}
static void stage(Work *w,const mf_fp4_backend *b,unsigned s,size_t o,size_t n){if(s==0)b->add_independent_lanes(w->v[0]+o,w->v[1]+o,w->v[4]+o,w->v[5]+o,n);else if(s==1){for(size_t i=0;i<n;++i)w->v[6][o+i]=(uint8_t)(w->v[4][o+i]^w->v[2][o+i]);}else b->add_independent_lanes(w->v[6]+o,w->v[3]+o,w->v[7]+o,w->v[8]+o,n);}
static void execute(Work *w,const mf_fp4_backend *b){if(!w->cell){stage(w,b,0,0,w->count);stage(w,b,1,0,w->count);stage(w,b,2,0,w->count);return;}size_t g=w->side/w->cell,cb=w->cell*w->cell;for(size_t y=0;y<g;++y)for(size_t x=0;x<g;++x){size_t o=(y*g+x)*cb;stage(w,b,0,o,cb);stage(w,b,1,o,cb);stage(w,b,2,o,cb);}}
static int verify(const Work *w,uint64_t start){for(size_t i=0;i<w->count;++i){size_t p=phys(i,w->side,w->cell);uint64_t q=start+i;uint8_t s,f,fs,ff;scalar(input(q,0),input(q,1),&s,&f);uint8_t m=(uint8_t)(s^input(q,2));scalar(m,input(q,3),&fs,&ff);if(w->v[4][p]!=s||w->v[5][p]!=f||w->v[6][p]!=m||w->v[7][p]!=fs||w->v[8][p]!=ff)return 0;}return 1;}
static uint64_t digest(const Work *w){uint64_t h=UINT64_C(1469598103934665603);for(size_t i=0;i<w->count;++i){size_t p=phys(i,w->side,w->cell);for(unsigned j=4;j<9;++j){h^=w->v[j][p];h*=UINT64_C(1099511628211);}}return h;}
static const char *arch(void){
#if defined(__aarch64__)
return "aarch64";
#elif defined(__x86_64__)
return "x86_64";
#else
return "unknown";
#endif
}
int main(int argc,char **argv){const char *worker="worker",*task="task";uint64_t start=0;size_t count=65536,cell=0;unsigned repeats=3;
for(int i=1;i<argc;++i){if(!strcmp(argv[i],"--worker-id")&&i+1<argc)worker=argv[++i];else if(!strcmp(argv[i],"--task-id")&&i+1<argc)task=argv[++i];else if(!strcmp(argv[i],"--start")&&i+1<argc)start=strtoull(argv[++i],0,10);else if(!strcmp(argv[i],"--count")&&i+1<argc)count=strtoull(argv[++i],0,10);else if(!strcmp(argv[i],"--cell-side")&&i+1<argc)cell=strtoull(argv[++i],0,10);else if(!strcmp(argv[i],"--repeats")&&i+1<argc)repeats=strtoul(argv[++i],0,10);else return 2;}
if(count<64||count%64||!repeats||repeats>7||(cell&&cell!=8&&cell!=16&&cell!=32&&cell!=64&&cell!=128))return 2;
Work w;if(!alloc_work(&w,count,cell)){free_work(&w);return 3;}init(&w,start);mf_fp4_backend b=mf_fp4_choose_backend();execute(&w,&b);if(!verify(&w,start)){free_work(&w);return 4;}
double t[7];for(unsigned r=0;r<repeats;++r){double a=seconds_now();execute(&w,&b);t[r]=seconds_now()-a;if(t[r]<=0)t[r]=1e-9;}if(!verify(&w,start)){free_work(&w);return 5;}
for (unsigned i = 0; i < repeats; ++i) {
    for (unsigned j = i + 1; j < repeats; ++j) {
        if (t[j] < t[i]) {
            double q = t[i]; t[i] = t[j]; t[j] = q;
        }
    }
}
double med = (repeats & 1u) ? t[repeats / 2u]
    : (t[repeats / 2u - 1u] + t[repeats / 2u]) / 2.0;
printf("{\"worker_id\":\"%s\",\"task_id\":\"%s\",\"architecture\":\"%s\",\"backend\":\"%s\",\"start\":%" PRIu64 ",\"count\":%zu,\"layout\":\"%s\",\"cell_side\":%zu,\"median_ms\":%.6f,\"bytes_per_second\":%.3f,\"checksum\":\"%016" PRIx64 "\",\"scalar_reference\":true}\n",worker,task,arch(),b.name,start,count,cell?"cell":"flat",cell,med*1000.0,(double)count/med,digest(&w));free_work(&w);return 0;}
