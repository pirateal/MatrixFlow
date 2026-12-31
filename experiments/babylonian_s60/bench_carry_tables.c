#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define BASE 60u
#define WIDTH 8u
#define SAMPLES 9u
#define TARGET_NS 50000000ull

typedef struct { uint8_t digit, carry; } cell;
static cell table[BASE][BASE][2];
static volatile uint64_t sink;

static uint64_t now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
static uint32_t rng_next(uint32_t *s) {
    uint32_t x=*s; x^=x<<13; x^=x>>17; x^=x<<5; *s=x; return x;
}
static void init_table(void) {
    for(unsigned a=0;a<BASE;a++) for(unsigned b=0;b<BASE;b++)
        for(unsigned c=0;c<2;c++) {
            unsigned v=a+b+c;
            table[a][b][c].digit=(uint8_t)(v%BASE);
            table[a][b][c].carry=(uint8_t)(v/BASE);
        }
}
static void add_divmod(const uint8_t *a,const uint8_t *b,uint8_t *o,size_t n) {
    for(size_t x=0;x<n;x++) {
        unsigned carry=0;
        for(int k=(int)WIDTH-1;k>=0;k--) {
            unsigned v=(unsigned)a[x*WIDTH+(unsigned)k]+b[x*WIDTH+(unsigned)k]+carry;
            carry=v/BASE; o[x*WIDTH+(unsigned)k]=(uint8_t)(v%BASE);
        }
    }
}
static void add_lookup(const uint8_t *a,const uint8_t *b,uint8_t *o,size_t n) {
    for(size_t x=0;x<n;x++) {
        unsigned carry=0;
        for(int k=(int)WIDTH-1;k>=0;k--) {
            cell v=table[a[x*WIDTH+(unsigned)k]][b[x*WIDTH+(unsigned)k]][carry];
            o[x*WIDTH+(unsigned)k]=v.digit; carry=v.carry;
        }
    }
}
static uint64_t hash_data(const uint8_t *p,size_t n) {
    uint64_t h=1469598103934665603ull;
    for(size_t i=0;i<n;i++){h^=p[i];h*=1099511628211ull;}
    return h;
}
static double run_case(const char *name,
    void (*fn)(const uint8_t*,const uint8_t*,uint8_t*,size_t),
    const uint8_t *a,const uint8_t *b,uint8_t *o,size_t n) {
    uint64_t samples[SAMPLES], total_items=0;
    for(unsigned s=0;s<SAMPLES;s++) {
        uint64_t start=now_ns(), elapsed=0, iterations=0;
        do {
            fn(a,b,o,n); iterations++;
            elapsed=now_ns()-start;
        } while(elapsed<TARGET_NS);
        samples[s]=elapsed/iterations;
        total_items+=iterations*n;
        sink^=hash_data(o,n*WIDTH)+(uint64_t)s;
    }
    for(unsigned i=0;i<SAMPLES;i++)for(unsigned j=i+1;j<SAMPLES;j++)
        if(samples[j]<samples[i]){uint64_t t=samples[i];samples[i]=samples[j];samples[j]=t;}
    printf("{\"case\":\"%s\",\"median_ns_per_batch\":%" PRIu64
           ",\"min_ns_per_batch\":%" PRIu64 ",\"max_ns_per_batch\":%" PRIu64
           ",\"items\":%" PRIu64 ",\"checksum\":\"%016" PRIx64 "\"}\n",
           name,samples[SAMPLES/2],samples[0],samples[SAMPLES-1],
           total_items,hash_data(o,n*WIDTH));
    return (double)samples[SAMPLES/2]/(double)n;
}
int main(void) {
    init_table();
    const size_t counts[]={512,4096,32768,262144,1048576};
    uint32_t seed=0x601234u;
    puts("{\"record\":\"benchmark\",\"name\":\"s60-carry-lookup-vs-divmod\",\"width\":8}");
    for(size_t p=0;p<sizeof(counts)/sizeof(counts[0]);p++) {
        size_t n=counts[p], bytes=n*WIDTH;
        uint8_t *a=malloc(bytes),*b=malloc(bytes),*x=malloc(bytes),*y=malloc(bytes);
        if(!a||!b||!x||!y)return 2;
        for(size_t i=0;i<bytes;i++){a[i]=(uint8_t)(rng_next(&seed)%60u);b[i]=(uint8_t)(rng_next(&seed)%60u);}
        add_divmod(a,b,x,n); add_lookup(a,b,y,n);
        if(hash_data(x,bytes)!=hash_data(y,bytes))return 3;
        for(size_t i=0;i<bytes;i++)if(x[i]!=y[i])return 4;
        printf("{\"record\":\"validation\",\"items\":%zu,\"working_set_bytes_per_operand\":%zu,\"correctness\":\"passed\"}\n",n,bytes);
        double div_ns=run_case("divmod",add_divmod,a,b,x,n);
        double lut_ns=run_case("lookup",add_lookup,a,b,y,n);
        printf("{\"record\":\"comparison\",\"comparison\":\"lookup_vs_divmod\",\"divmod_ns_per_item\":%.3f,"
               "\"lookup_ns_per_item\":%.3f,\"lookup_speedup\":%.4f}\n",
               div_ns,lut_ns,div_ns/lut_ns);
        free(a);free(b);free(x);free(y);
    }
    printf("{\"record\":\"completion\",\"sink\":%" PRIu64 "}\n",sink);
    return 0;
}
