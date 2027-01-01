#define _GNU_SOURCE
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
static int cmp_double(const void *a, const void *b) {
    double x=*(const double *)a, y=*(const double *)b;
    return (x>y)-(x<y);
}
static double median(double *v, int n) {
    qsort(v, (size_t)n, sizeof(*v), cmp_double);
    return n&1 ? v[n/2] : (v[n/2-1]+v[n/2])*0.5;
}
int main(int argc, char **argv) {
    const size_t max_bytes = argc>1 ? (size_t)strtoull(argv[1],NULL,10) : (size_t)256<<20;
    const size_t sizes[]={16<<10,32<<10,64<<10,128<<10,256<<10,512<<10,1<<20,2<<20,4<<20,8<<20,16<<20,32<<20,64<<20,128<<20,256<<20};
    volatile uint64_t sink=0;
    for(size_t si=0;si<sizeof(sizes)/sizeof(sizes[0]);++si) {
        size_t bytes=sizes[si]; if(bytes>max_bytes) continue;
        size_t n=bytes/sizeof(uint64_t);
        uint64_t *a=NULL;
        if(posix_memalign((void **)&a,64,n*sizeof(*a))!=0) { fprintf(stderr,"allocation failed: %zu\n",bytes); return 2; }
        for(size_t i=0;i<n;++i) a[i]=(uint64_t)(i*0x9e3779b97f4a7c15ULL+17);
        int reps=bytes<=1<<20?1000:bytes<=8<<20?300:bytes<=32<<20?100:40;
        double bw[7]; uint64_t checksum=0;
        for(int s=0;s<7;++s) {
            uint64_t sum=0; double t0=now_s();
            for(int r=0;r<reps;++r) {
                /* Prevent unchanged scans being hoisted out of repetitions. */
                __asm__ __volatile__("" ::: "memory");
                uint64_t local=0;
                for(size_t i=0;i<n;i+=8)
                    local+=a[i]+a[i+1]+a[i+2]+a[i+3]+a[i+4]+a[i+5]+a[i+6]+a[i+7];
                sum+=local+(uint64_t)r;
            }
            double dt=now_s()-t0;
            bw[s]=((double)bytes*(double)reps)/(dt*1e9);
            checksum+=sum;
        }
        /* Dependent pointer chase: one cache-line-sized stride per dependent load.
           This measures latency sensitivity, not bulk memory bandwidth. */
        size_t stride=64/sizeof(uint64_t), slots=n/stride;
        size_t *next=malloc(slots*sizeof(*next));
        if(!next || slots<2) { free(next); free(a); return 3; }
        size_t *perm=malloc(slots*sizeof(*perm));
        if(!perm) { free(next); free(a); return 4; }
        for(size_t i=0;i<slots;++i) perm[i]=i;
        uint64_t rng=0x6a09e667f3bcc909ULL ^ (uint64_t)bytes;
        for(size_t i=slots-1;i>0;--i) {
            rng^=rng<<13; rng^=rng>>7; rng^=rng<<17;
            size_t j=(size_t)(rng%(i+1)); size_t tmp=perm[i]; perm[i]=perm[j]; perm[j]=tmp;
        }
        for(size_t i=0;i<slots;++i) next[perm[i]]=perm[(i+1)%slots];
        size_t p=perm[0]; const size_t chase_steps=slots<2000000?slots*8:16000000;
        for(size_t i=0;i<chase_steps/slots+1;++i) p=next[p];
        double lat[7];
        for(int s=0;s<7;++s) {
            p=(size_t)s%slots; double t0=now_s();
            for(size_t i=0;i<chase_steps;++i) p=next[p];
            double dt=now_s()-t0;
            lat[s]=dt*1e9/(double)chase_steps;
        }
        sink^=checksum^(uint64_t)p;
        printf("{\"working_set_bytes\":%zu,\"stream_repetitions\":%d,\"stream_median_GB_per_s\":%.4f,\"dependent_chase_median_ns\":%.3f,\"samples\":7,\"checksum\":%" PRIu64 "}\n",
               bytes,reps,median(bw,7),median(lat,7),checksum);
        free(perm); free(next); free(a);
    }
    fprintf(stderr,"sink=%" PRIu64 "\n",(uint64_t)sink);
    return 0;
}
