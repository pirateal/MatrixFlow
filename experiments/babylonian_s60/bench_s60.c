#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static volatile uint64_t sink;
static uint64_t now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
static uint32_t next_u32(uint32_t *s) {
    uint32_t x=*s; x^=x<<13; x^=x>>17; x^=x<<5; *s=x; return x;
}
static uint32_t encode4(const uint8_t *p) {
    return (((uint32_t)p[0]*60u+p[1])*60u+p[2])*60u+p[3];
}
static void add4(const uint8_t *a,const uint8_t *b,uint8_t *o) {
    unsigned carry=0;
    for (int i=3;i>=0;--i) {
        unsigned sum=(unsigned)a[i]+(unsigned)b[i]+carry;
        o[i]=(uint8_t)(sum%60u); carry=sum/60u;
    }
}
static uint64_t hash_bytes(const uint8_t *p,size_t n) {
    uint64_t h=1469598103934665603ull;
    for(size_t i=0;i<n;++i){h^=p[i];h*=1099511628211ull;} return h;
}
static uint64_t hash_words(const uint32_t *p,size_t n) {
    uint64_t h=1469598103934665603ull;
    for(size_t i=0;i<n;++i) for(unsigned j=0;j<4;++j){
        h^=(uint8_t)(p[i]>>(j*8)); h*=1099511628211ull;
    } return h;
}
int main(void) {
    const size_t sizes[]={4096,32768,262144,2097152,16777216};
    const unsigned repeats=5; uint32_t rng=0x5A601234u;
    puts("{\"benchmark\":\"s60-vs-u32-add\",\"version\":1,\"results\":[");
    for(size_t si=0;si<sizeof(sizes)/sizeof(sizes[0]);++si){
        size_t bytes=sizes[si], n=bytes/4;
        uint8_t *a=malloc(bytes),*b=malloc(bytes),*os=malloc(bytes);
        uint32_t *wa=malloc(n*sizeof(uint32_t)),*wb=malloc(n*sizeof(uint32_t));
        uint32_t *ou=malloc(n*sizeof(uint32_t));
        if(!a||!b||!os||!wa||!wb||!ou) return 2;
        for(size_t i=0;i<n;++i){
            for(unsigned d=0;d<4;++d){
                a[i*4+d]=(uint8_t)(next_u32(&rng)%60u);
                b[i*4+d]=(uint8_t)(next_u32(&rng)%60u);
            }
            wa[i]=encode4(&a[i*4]); wb[i]=encode4(&b[i*4]);
        }
        uint64_t st=0,ut=0,hs=0,hu=0;
        for(unsigned r=0;r<repeats;++r){
            uint64_t t=now_ns();
            for(size_t i=0;i<n;++i) add4(&a[i*4],&b[i*4],&os[i*4]);
            st+=now_ns()-t;
            t=now_ns();
            for(size_t i=0;i<n;++i) ou[i]=(wa[i]+wb[i])%12960000u;
            ut+=now_ns()-t;
            hs=hash_bytes(os,bytes); hu=hash_words(ou,n);
        }
        for(size_t i=0;i<n;++i){
            if(encode4(&os[i*4])!=ou[i]){
                fprintf(stderr,"correctness mismatch at %zu\n",i); return 3;
            }
        }
        sink^=hs^hu;
        printf("%s{\"working_set_bytes\":%zu,\"items\":%zu,\"repeats\":%u,"
               "\"s60_ns_total\":%" PRIu64 ",\"u32_ns_total\":%" PRIu64 ","
               "\"s60_checksum\":%" PRIu64 ",\"u32_checksum\":%" PRIu64 ","
               "\"correctness\":\"passed\"}",
               si?",":"",bytes,n,repeats,st,ut,hs,hu);
        free(a);free(b);free(os);free(wa);free(wb);free(ou);
    }
    printf("],\"sink\":%" PRIu64 "}\n",sink);
    return 0;
}
