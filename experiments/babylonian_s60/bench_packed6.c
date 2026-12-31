#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define BASE 60u
#define WIDTH 8u
#define TARGET_NS 50000000ull

static volatile uint64_t sink;
static uint64_t now_ns(void) {
    struct timespec t;
    if(clock_gettime(CLOCK_MONOTONIC,&t)!=0)return 0;
    return (uint64_t)t.tv_sec*1000000000ull+(uint64_t)t.tv_nsec;
}
static uint32_t next_u32(uint32_t *s) {
    uint32_t x=*s;x^=x<<13;x^=x>>17;x^=x<<5;*s=x;return x;
}
static size_t packed_size(size_t digits){return (digits*6u+7u)/8u;}
static void set6(uint8_t *p,size_t index,uint8_t value) {
    size_t bit=index*6u, byte=bit>>3;
    unsigned shift=(unsigned)(bit&7u);
    uint16_t word=(uint16_t)(((uint16_t)p[byte]<<8)|p[byte+1u]);
    uint16_t mask=(uint16_t)(63u<<(10u-shift));
    word=(uint16_t)((word&~mask)|((uint16_t)value<<(10u-shift)));
    p[byte]=(uint8_t)(word>>8);p[byte+1u]=(uint8_t)word;
}
static uint8_t get6(const uint8_t *p,size_t index) {
    size_t bit=index*6u,byte=bit>>3;
    unsigned shift=(unsigned)(bit&7u);
    uint16_t word=(uint16_t)(((uint16_t)p[byte]<<8)|p[byte+1u]);
    return (uint8_t)((word>>(10u-shift))&63u);
}
static void pack6(const uint8_t *src,uint8_t *dst,size_t digits) {
    size_t bytes=packed_size(digits);
    for(size_t i=0;i<bytes+1u;i++)dst[i]=0;
    for(size_t i=0;i<digits;i++)set6(dst,i,src[i]);
}
static int unpack6(const uint8_t *src,uint8_t *dst,size_t digits) {
    for(size_t i=0;i<digits;i++){dst[i]=get6(src,i);if(dst[i]>=BASE)return 0;}
    return 1;
}
static void add_byte(const uint8_t *a,const uint8_t *b,uint8_t *o,size_t items) {
    for(size_t n=0;n<items;n++){
        unsigned carry=0;
        for(int k=(int)WIDTH-1;k>=0;k--){
            unsigned v=(unsigned)a[n*WIDTH+(unsigned)k]+b[n*WIDTH+(unsigned)k]+carry;
            o[n*WIDTH+(unsigned)k]=(uint8_t)(v%BASE);carry=v/BASE;
        }
    }
}
static void add_packed(const uint8_t *a,const uint8_t *b,uint8_t *o,size_t items) {
    size_t digits=items*WIDTH,bytes=packed_size(digits);
    for(size_t i=0;i<bytes+1u;i++)o[i]=0;
    for(size_t n=0;n<items;n++){
        unsigned carry=0;
        for(int k=(int)WIDTH-1;k>=0;k--){
            size_t index=n*WIDTH+(unsigned)k;
            unsigned v=(unsigned)get6(a,index)+get6(b,index)+carry;
            set6(o,index,(uint8_t)(v%BASE));carry=v/BASE;
        }
    }
}
static uint64_t hash_data(const uint8_t *p,size_t n) {
    uint64_t h=1469598103934665603ull;
    for(size_t i=0;i<n;i++){h^=p[i];h*=1099511628211ull;}return h;
}
static uint64_t measure(void (*fn)(const uint8_t*,const uint8_t*,uint8_t*,size_t),
 const uint8_t *a,const uint8_t *b,uint8_t *o,size_t items,size_t output_bytes) {
    uint64_t samples[9];
    for(unsigned s=0;s<9;s++){
        uint64_t start=now_ns(),elapsed=0,iterations=0;
        do{fn(a,b,o,items);iterations++;elapsed=now_ns()-start;}while(elapsed<TARGET_NS);
        samples[s]=elapsed/iterations;
        sink^=hash_data(o,output_bytes)+(uint64_t)s;
    }
    for(unsigned i=0;i<9;i++)for(unsigned j=i+1;j<9;j++)
        if(samples[j]<samples[i]){uint64_t t=samples[i];samples[i]=samples[j];samples[j]=t;}
    return samples[4];
}
static void byte_adapter(const uint8_t*a,const uint8_t*b,uint8_t*o,size_t n){add_byte(a,b,o,n);}
static void packed_adapter(const uint8_t*a,const uint8_t*b,uint8_t*o,size_t n){add_packed(a,b,o,n);}
int main(void) {
    const size_t counts[]={512,4096,32768,262144,1048576};
    uint32_t seed=0x60B17E5u;
    puts("{\"record\":\"benchmark\",\"name\":\"s60-byte-vs-packed-six-add\",\"width\":8}");
    for(size_t p=0;p<sizeof(counts)/sizeof(counts[0]);p++){
        size_t items=counts[p],digits=items*WIDTH,bytes=digits,packed=packed_size(digits);
        uint8_t *a=malloc(bytes),*b=malloc(bytes),*outb=malloc(bytes),*check=malloc(bytes);
        uint8_t *pa=calloc(packed+1u,1),*pb=calloc(packed+1u,1),*po=calloc(packed+1u,1);
        if(!a||!b||!outb||!check||!pa||!pb||!po)return 2;
        for(size_t i=0;i<digits;i++){a[i]=(uint8_t)(next_u32(&seed)%BASE);b[i]=(uint8_t)(next_u32(&seed)%BASE);}
        pack6(a,pa,digits);pack6(b,pb,digits);
        add_byte(a,b,outb,items);add_packed(pa,pb,po,items);
        if(!unpack6(po,check,digits))return 3;
        for(size_t i=0;i<digits;i++)if(check[i]!=outb[i])return 4;
        printf("{\"record\":\"validation\",\"items\":%zu,\"byte_operand_bytes\":%zu,\"packed_operand_bytes\":%zu,\"correctness\":\"passed\"}\n",items,bytes,packed);
        uint64_t bt=measure(byte_adapter,a,b,outb,items,bytes);
        uint64_t pt=measure(packed_adapter,pa,pb,po,items,packed);
        printf("{\"record\":\"comparison\",\"items\":%zu,\"byte_ns_per_item\":%.3f,\"packed6_ns_per_item\":%.3f,\"packed6_speedup\":%.4f,\"storage_ratio\":%.4f}\n",
            items,(double)bt/items,(double)pt/items,(double)bt/(double)pt,(double)bytes/(double)packed);
        free(a);free(b);free(outb);free(check);free(pa);free(pb);free(po);
    }
    printf("{\"record\":\"completion\",\"sink\":%" PRIu64 "}\n",sink);
    return 0;
}
