#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <inttypes.h>
#include <string.h>
#include <time.h>

#define LANES 64u
#define ALL_LANES UINT64_MAX

static volatile uint64_t sink;
static uint64_t now_ns(void){struct timespec t; if(clock_gettime(CLOCK_MONOTONIC,&t)!=0)return 0;return(uint64_t)t.tv_sec*1000000000ull+(uint64_t)t.tv_nsec;}

/* Each bit position is an independent Boolean lane. */
static inline uint64_t lut2_bitslice(uint64_t a,uint64_t b,uint8_t truth){
    uint64_t na=~a,nb=~b;
    uint64_t m0=(truth&1u)?ALL_LANES:0;
    uint64_t m1=(truth&2u)?ALL_LANES:0;
    uint64_t m2=(truth&4u)?ALL_LANES:0;
    uint64_t m3=(truth&8u)?ALL_LANES:0;
    return (na&nb&m0)|(na&b&m1)|(a&nb&m2)|(a&b&m3);
}
static inline uint8_t lut2_scalar(uint8_t a,uint8_t b,uint8_t truth){
    return(uint8_t)((truth>>((a<<1)|b))&1u);
}
static int test_luts(void){
    for(unsigned t=0;t<16;t++){
        uint64_t a=0,b=0;
        for(unsigned lane=0;lane<64;lane++){
            unsigned av=(lane>>0)&1u,bv=(lane>>1)&1u;
            if(av) a|=UINT64_C(1)<<lane;
            if(bv) b|=UINT64_C(1)<<lane;
        }
        uint64_t got=lut2_bitslice(a,b,(uint8_t)t);
        for(unsigned lane=0;lane<64;lane++){
            uint8_t expected=lut2_scalar((uint8_t)(a>>lane&1u),(uint8_t)(b>>lane&1u),(uint8_t)t);
            if(((got>>lane)&1u)!=expected){fprintf(stderr,"LUT mismatch truth=%u lane=%u\n",t,lane);return 1;}
        }
    }
    puts("PASS all 16 LUT2 functions across 64 packed lanes");
    return 0;
}
static void full_adder_bitslice(uint64_t a,uint64_t b,uint64_t ci,uint64_t*sum,uint64_t*co){
    uint64_t p=a^b;
    *sum=p^ci;
    *co=(a&b)|(p&ci);
}
static int test_full_adder(void){
    uint64_t a=0,b=0,ci=0;
    for(unsigned lane=0;lane<64;lane++){
        unsigned x=lane&1u,y=(lane>>1)&1u,z=(lane>>2)&1u;
        if(x) a|=UINT64_C(1)<<lane;
        if(y) b|=UINT64_C(1)<<lane;
        if(z) ci|=UINT64_C(1)<<lane;
    }
    uint64_t s,c;full_adder_bitslice(a,b,ci,&s,&c);
    for(unsigned lane=0;lane<64;lane++){
        unsigned x=(unsigned)(a>>lane&1u),y=(unsigned)(b>>lane&1u),z=(unsigned)(ci>>lane&1u);
        unsigned v=x+y+z;
        if((unsigned)(s>>lane&1u)!=(v&1u)||(unsigned)(c>>lane&1u)!=(v>>1)){
            fprintf(stderr,"full adder mismatch lane=%u\n",lane);return 1;
        }
    }
    puts("PASS 64-lane full adder truth table");
    return 0;
}
static uint64_t rng_next(uint64_t*x){*x^=*x<<13;*x^=*x>>7;*x^=*x<<17;return*x;}
static int test_random_batches(void){
    uint64_t seed=UINT64_C(0x9e3779b97f4a7c15);
    for(unsigned batch=0;batch<10000;batch++){
        uint64_t a=rng_next(&seed),b=rng_next(&seed),ci=rng_next(&seed),s,c;
        full_adder_bitslice(a,b,ci,&s,&c);
        for(unsigned lane=0;lane<64;lane++){
            unsigned x=(unsigned)(a>>lane&1u),y=(unsigned)(b>>lane&1u),z=(unsigned)(ci>>lane&1u),v=x+y+z;
            if((unsigned)(s>>lane&1u)!=(v&1u)||(unsigned)(c>>lane&1u)!=(v>>1))return 2;
        }
    }
    puts("PASS 640,000 randomized full-adder lane cases");
    return 0;
}
static double bench_scalar(const uint64_t*a,const uint64_t*b,const uint64_t*ci,size_t batches,unsigned reps){
    uint64_t acc=0,t=now_ns();
    for(unsigned r=0;r<reps;r++)for(size_t i=0;i<batches;i++)for(unsigned lane=0;lane<64;lane++){
        unsigned v=(unsigned)(a[i]>>lane&1u)+(unsigned)(b[i]>>lane&1u)+(unsigned)(ci[i]>>lane&1u);
        acc+=(v&1u)+((v>>1)<<1);
    }
    uint64_t e=now_ns();sink+=acc;return(double)(e-t)/reps;
}
static double bench_bitslice(const uint64_t*a,const uint64_t*b,const uint64_t*ci,size_t batches,unsigned reps){
    uint64_t acc=0,t=now_ns();
    for(unsigned r=0;r<reps;r++)for(size_t i=0;i<batches;i++){
        uint64_t s,c;full_adder_bitslice(a[i],b[i],ci[i],&s,&c);
        acc+=(uint64_t)__builtin_popcountll(s)+2u*(uint64_t)__builtin_popcountll(c);
    }
    uint64_t e=now_ns();sink+=acc;return(double)(e-t)/reps;
}
static int benchmark(void){
    const size_t batches=65536;const unsigned reps=8;
    uint64_t*a=malloc(batches*sizeof(*a)),*b=malloc(batches*sizeof(*b)),*ci=malloc(batches*sizeof(*ci));
    if(!a||!b||!ci)return 1;
    uint64_t seed=1234567;
    for(size_t i=0;i<batches;i++){a[i]=rng_next(&seed);b[i]=rng_next(&seed);ci[i]=rng_next(&seed);}
    /* Validate every bit of every batch before timing. */
    for(size_t i=0;i<batches;i++){
        uint64_t s,c;full_adder_bitslice(a[i],b[i],ci[i],&s,&c);
        for(unsigned lane=0;lane<64;lane++){
            unsigned v=(unsigned)(a[i]>>lane&1u)+(unsigned)(b[i]>>lane&1u)+(unsigned)(ci[i]>>lane&1u);
            if((unsigned)(s>>lane&1u)!=(v&1u)||(unsigned)(c>>lane&1u)!=(v>>1))return 2;
        }
    }
    double scalar=bench_scalar(a,b,ci,batches,reps),bits=bench_bitslice(a,b,ci,batches,reps);
    printf("BENCH batches=%zu lanes_per_batch=64 scalar_ns=%.0f bitslice_ns=%.0f speedup=%.3fx\n",batches,scalar,bits,scalar/bits);
    free(a);free(b);free(ci);return 0;
}
int main(void){
    if(test_luts()||test_full_adder()||test_random_batches()||benchmark())return 1;
    printf("ALL BIT-SLICED TESTS PASSED sink=%"PRIu64"\n",sink);return 0;
}
