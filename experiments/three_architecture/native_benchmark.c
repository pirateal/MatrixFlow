#define _POSIX_C_SOURCE 200809L
#include "matrixflow_fp4_kernels.h"
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MEM 256u
#define REGS 8u
#define VECTOR_N 64u
#define MAX_REPEATS 32u

typedef enum { FP4=0, HEX=1, MD=2 } Arch;
typedef struct { uint8_t regs[8], ram[256]; } FP4State;
typedef struct { uint8_t regs[4][4], ram[16][16]; } HexState;
typedef struct { uint8_t regs[2][2][4], ram[2][16][16]; } MDState;
typedef struct { Arch arch; union { FP4State fp4; HexState hex; MDState md; } u; } CPU;
typedef struct { int op, a, b, c, d, e; } Ins;

enum { LOADi, LOAD, STORE, ADD, ADD4, VADD4, XOR, CMP, JNZ, HALT };

static const Ins program[] = {
    {LOADi,0,0x2d,0,0,0}, {LOADi,1,0x13,0,0,0},
    {ADD,2,0,1,0,0}, {XOR,3,2,0,0,0}, {STORE,42,3,0,0,0},
    {LOAD,4,42,0,0,0}, {ADD,5,4,1,0,0}, {CMP,6,5,5,0,0},
    {JNZ,6,10,0,0,0}, {LOADi,7,0xee,0,0,0}, {HALT,0,0,0,0,0}
};
static const Ins not_taken[] = {
    {LOADi,0,0,0,0,0}, {JNZ,0,3,0,0,0},
    {LOADi,1,0x5a,0,0,0}, {HALT,0,0,0,0,0}
};
static const Ins lane_add_one[] = { {ADD4,2,3,0,1,0}, {HALT,0,0,0,0,0} };
static const Ins vector_add_one[] = { {VADD4,0,1,2,3,4}, {HALT,0,0,0,0,0} };

static mf_fp4_backend selected_backend = {"scalar", mf_fp4_add_scalar, mf_fp4_add_lanes_scalar};

static inline uint8_t ng(const uint8_t *p, unsigned n) {
    uint8_t v = p[n >> 1];
    return (uint8_t)((n & 1u) ? (v >> 4) : (v & 15u));
}
static inline void ns(uint8_t *p, unsigned n, uint8_t v) {
    unsigned i = n >> 1;
    v &= 15u;
    if (n & 1u) p[i] = (uint8_t)((p[i] & 15u) | (v << 4));
    else p[i] = (uint8_t)((p[i] & 240u) | v);
}
static inline uint8_t rg(const CPU *c, unsigned i) {
    switch (c->arch) {
    case FP4:
        return (uint8_t)(ng(c->u.fp4.regs, 2u*i) | (ng(c->u.fp4.regs, 2u*i+1u) << 4));
    case HEX: {
        unsigned a=2u*i, b=a+1u;
        return (uint8_t)(c->u.hex.regs[a/4u][a%4u] | (c->u.hex.regs[b/4u][b%4u] << 4));
    }
    default: {
        unsigned a=2u*i, b=a+1u;
        return (uint8_t)(c->u.md.regs[a/8u][(a/4u)%2u][a%4u] |
                         (c->u.md.regs[b/8u][(b/4u)%2u][b%4u] << 4));
    }
    }
}
static inline void rs(CPU *c, unsigned i, uint8_t v) {
    switch (c->arch) {
    case FP4:
        ns(c->u.fp4.regs, 2u*i, v); ns(c->u.fp4.regs, 2u*i+1u, (uint8_t)(v >> 4)); break;
    case HEX: {
        unsigned a=2u*i, b=a+1u;
        c->u.hex.regs[a/4u][a%4u] = v & 15u;
        c->u.hex.regs[b/4u][b%4u] = (v >> 4) & 15u; break;
    }
    default: {
        unsigned a=2u*i, b=a+1u;
        c->u.md.regs[a/8u][(a/4u)%2u][a%4u] = v & 15u;
        c->u.md.regs[b/8u][(b/4u)%2u][b%4u] = (v >> 4) & 15u; break;
    }
    }
}
static inline uint8_t mg(const CPU *c, unsigned a) {
    a &= 255u;
    switch (c->arch) {
    case FP4:
        return (uint8_t)(ng(c->u.fp4.ram, 2u*a) | (ng(c->u.fp4.ram, 2u*a+1u) << 4));
    case HEX:
        return c->u.hex.ram[a >> 4][a & 15u];
    default:
        return (uint8_t)(c->u.md.ram[(2u*a)/256u][((2u*a)/16u)%16u][(2u*a)%16u] |
                         (c->u.md.ram[(2u*a+1u)/256u][((2u*a+1u)/16u)%16u][(2u*a+1u)%16u] << 4));
    }
}
static inline void ms(CPU *c, unsigned a, uint8_t v) {
    a &= 255u;
    switch (c->arch) {
    case FP4:
        ns(c->u.fp4.ram, 2u*a, v); ns(c->u.fp4.ram, 2u*a+1u, (uint8_t)(v >> 4)); break;
    case HEX:
        c->u.hex.ram[a >> 4][a & 15u] = v; break;
    default:
        c->u.md.ram[(2u*a)/256u][((2u*a)/16u)%16u][(2u*a)%16u] = v & 15u;
        c->u.md.ram[(2u*a+1u)/256u][((2u*a+1u)/16u)%16u][(2u*a+1u)%16u] = (v >> 4) & 15u;
        break;
    }
}
static inline uint8_t add8(uint8_t a, uint8_t b) {
    unsigned lo=(a & 15u)+(b & 15u), hi=(a >> 4)+(b >> 4)+(lo >> 4);
    return (uint8_t)(((hi & 15u) << 4) | (lo & 15u));
}
static uint64_t run(CPU *c, const Ins *p, size_t n, uint64_t reps) {
    uint64_t done=0;
    for (uint64_t r=0; r<reps; ++r) {
        size_t pc=0;
        while (pc<n) {
            Ins x=p[pc]; ++done;
            switch (x.op) {
            case LOADi: rs(c,(unsigned)x.a,(uint8_t)x.b); break;
            case LOAD: rs(c,(unsigned)x.a,mg(c,(unsigned)x.b)); break;
            case STORE: ms(c,(unsigned)x.a,rg(c,(unsigned)x.b)); break;
            case ADD: rs(c,(unsigned)x.a,add8(rg(c,(unsigned)x.b),rg(c,(unsigned)x.c))); break;
            case ADD4: {
                unsigned av=rg(c,(unsigned)x.c), bv=rg(c,(unsigned)x.d);
                unsigned lo=(av & 15u)+(bv & 15u), hi=(av >> 4)+(bv >> 4);
                uint8_t sum=(uint8_t)(((hi & 15u) << 4) | (lo & 15u));
                uint8_t flags=(uint8_t)((lo >> 4) | ((hi >> 4) << 1));
                rs(c,(unsigned)x.a,sum); rs(c,(unsigned)x.b,flags); break;
            }
            case VADD4: {
                unsigned dst_sum=rg(c,(unsigned)x.a), dst_flags=rg(c,(unsigned)x.b);
                unsigned src_a=rg(c,(unsigned)x.c), src_b=rg(c,(unsigned)x.d);
                unsigned len=rg(c,(unsigned)x.e);
                uint8_t a_buf[256], b_buf[256], sum_buf[256], flags_buf[256];
                if (len>MEM || selected_backend.add_independent_lanes==NULL) abort();
                for (unsigned i=0; i<len; ++i) {
                    a_buf[i]=mg(c,src_a+i); b_buf[i]=mg(c,src_b+i);
                }
                selected_backend.add_independent_lanes(a_buf,b_buf,sum_buf,flags_buf,len);
                for (unsigned i=0; i<len; ++i) {
                    ms(c,dst_sum+i,sum_buf[i]); ms(c,dst_flags+i,flags_buf[i]);
                }
                break;
            }
            case XOR: rs(c,(unsigned)x.a,(uint8_t)(rg(c,(unsigned)x.b)^rg(c,(unsigned)x.c))); break;
            case CMP: rs(c,(unsigned)x.a,(uint8_t)(rg(c,(unsigned)x.b)==rg(c,(unsigned)x.c))); break;
            case JNZ: if (rg(c,(unsigned)x.a)!=0) { pc=(size_t)x.b; continue; } break;
            case HALT: pc=n; continue;
            default: abort();
            }
            ++pc;
        }
    }
    return done;
}
static uint64_t hash_state(const CPU *c) {
    uint64_t h=UINT64_C(1469598103934665603);
    for (unsigned i=0;i<REGS;++i) { h^=rg(c,i); h*=UINT64_C(1099511628211); }
    for (unsigned i=0;i<MEM;++i) { h^=mg(c,i); h*=UINT64_C(1099511628211); }
    return h;
}
static double seconds(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC,&t)!=0) return 0.0;
    return (double)t.tv_sec+(double)t.tv_nsec/1e9;
}
static void init(CPU *c, Arch a) { memset(c,0,sizeof(*c)); c->arch=a; }
static void init_vector_workload(CPU *c) {
    for (unsigned i=0;i<VECTOR_N;++i) {
        ms(c,i,(uint8_t)(i*37u+0xabu));
        ms(c,64u+i,(uint8_t)(i*91u+0x23u));
    }
    rs(c,0,128); rs(c,1,192); rs(c,2,0); rs(c,3,64); rs(c,4,VECTOR_N);
}
static int verify(void) {
    uint64_t base_expected=0, vector_expected=0;
    for (int a=0;a<3;++a) {
        CPU c; init(&c,(Arch)a);
        if (run(&c,program,sizeof(program)/sizeof(program[0]),1)!=10 ||
            rg(&c,2)!=0x40 || rg(&c,3)!=0x6d || mg(&c,42)!=0x6d ||
            rg(&c,4)!=0x6d || rg(&c,5)!=0x80 || rg(&c,6)!=1 || rg(&c,7)!=0) return 0;
        run(&c,not_taken,sizeof(not_taken)/sizeof(not_taken[0]),1);
        if (rg(&c,1)!=0x5a) return 0;
        uint64_t bh=hash_state(&c);
        if (a==0) base_expected=bh; else if (bh!=base_expected) return 0;
        for (unsigned av=0;av<256;++av) {
            for (unsigned bv=0;bv<256;++bv) {
                rs(&c,0,(uint8_t)av); rs(&c,1,(uint8_t)bv);
                if (run(&c,lane_add_one,sizeof(lane_add_one)/sizeof(lane_add_one[0]),1)!=2) return 0;
                unsigned lo=(av & 15u)+(bv & 15u), hi=(av >> 4)+(bv >> 4);
                uint8_t expected_sum=(uint8_t)(((hi & 15u)<<4)|(lo & 15u));
                uint8_t expected_flags=(uint8_t)((lo>>4)|((hi>>4)<<1));
                if (rg(&c,2)!=expected_sum || rg(&c,3)!=expected_flags || (rg(&c,3)&0xfcu)!=0) return 0;
            }
        }
        init_vector_workload(&c);
        if (run(&c,vector_add_one,sizeof(vector_add_one)/sizeof(vector_add_one[0]),1)!=2) return 0;
        for (unsigned i=0;i<VECTOR_N;++i) {
            unsigned av=mg(&c,i), bv=mg(&c,64u+i);
            unsigned lo=(av&15u)+(bv&15u), hi=(av>>4)+(bv>>4);
            uint8_t expected_sum=(uint8_t)(((hi&15u)<<4)|(lo&15u));
            uint8_t expected_flags=(uint8_t)((lo>>4)|((hi>>4)<<1));
            if (mg(&c,128u+i)!=expected_sum || mg(&c,192u+i)!=expected_flags) return 0;
        }
        uint64_t vh=hash_state(&c);
        if (a==0) vector_expected=vh; else if (vh!=vector_expected) return 0;
    }
    return 1;
}
static const char *names[]={"fp4","hex","multidimensional"};
static double median(double *v,unsigned n) {
    for (unsigned i=0;i<n;++i) for (unsigned j=i+1;j<n;++j)
        if (v[j]<v[i]) { double t=v[i]; v[i]=v[j]; v[j]=t; }
    return (n&1u) ? v[n/2u] : (v[n/2u-1u]+v[n/2u])/2.0;
}
int main(int argc,char **argv) {
    uint64_t iterations=1000000;
    unsigned repeats=3;
    for (int i=1;i<argc;++i) {
        if (!strcmp(argv[i],"--iterations") && i+1<argc) iterations=strtoull(argv[++i],NULL,10);
        else if (!strcmp(argv[i],"--repeats") && i+1<argc) repeats=(unsigned)strtoul(argv[++i],NULL,10);
        else { fprintf(stderr,"usage: %s [--iterations N] [--repeats N]\n",argv[0]); return 2; }
    }
    if (!iterations || !repeats || repeats>MAX_REPEATS) { fprintf(stderr,"invalid iterations/repeats\n"); return 2; }
    selected_backend=mf_fp4_choose_backend();
    if (selected_backend.add_independent_lanes==NULL || !verify()) {
        fprintf(stderr,"correctness verification failed\n"); return 1;
    }
    printf("{\"schema\":\"matrixflow-native-three-architecture-v2\",\"compiler\":\"%s\",\"iterations\":%" PRIu64 ",\"repeats\":%u,\"correctness\":\"passed\",\"fp4_lane_exhaustive_pairs\":65536,\"vadd4_vector_length\":%u,\"selected_fp4_backend\":\"%s\",\"benchmarks\":[\n",
           __VERSION__,iterations,repeats,VECTOR_N,selected_backend.name);
    for (int a=0;a<3;++a) {
        double rates[MAX_REPEATS], vector_rates[MAX_REPEATS];
        uint64_t count=0, base_hash=0, vector_hash=0;
        for (unsigned r=0;r<repeats;++r) {
            CPU c; init(&c,(Arch)a);
            double start=seconds();
            count=run(&c,program,sizeof(program)/sizeof(program[0]),iterations);
            double elapsed=seconds()-start; if (elapsed<=0.0) elapsed=1e-9;
            rates[r]=(double)count/elapsed; base_hash=hash_state(&c);
        }
        for (unsigned r=0;r<repeats;++r) {
            CPU c; init(&c,(Arch)a); init_vector_workload(&c);
            double start=seconds();
            (void)run(&c,vector_add_one,sizeof(vector_add_one)/sizeof(vector_add_one[0]),iterations);
            double elapsed=seconds()-start; if (elapsed<=0.0) elapsed=1e-9;
            vector_rates[r]=((double)iterations*(double)VECTOR_N*2.0)/elapsed;
            vector_hash=hash_state(&c);
        }
        double base_median=median(rates,repeats);
        double vector_median=median(vector_rates,repeats);
        printf("%s{\"architecture\":\"%s\",\"instructions\":%" PRIu64 ",\"median_instructions_per_second\":%.2f,\"median_programs_per_second\":%.2f,\"base_state_checksum\":\"%016" PRIx64 "\",\"vector_backend\":\"%s\",\"vadd4_bytes_per_instruction\":%u,\"median_vadd4_lane_additions_per_second\":%.2f,\"vadd4_state_checksum\":\"%016" PRIx64 "\"}",
               a?",":"",names[a],count,base_median,base_median/10.0,base_hash,
               selected_backend.name,VECTOR_N,vector_median,vector_hash);
        printf("%s\n",a==2?"":",");
    }
    puts("]}");
    return 0;
}
