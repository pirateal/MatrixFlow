#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__GNUC__) || defined(__clang__)
#define NOINLINE __attribute__((noinline))
#else
#define NOINLINE
#endif

/* FP4 here means a four-bit LUT2 truth-table descriptor, not IEEE FP4. */
static inline uint64_t lut2(uint64_t a,uint64_t b,uint8_t t) {
    uint64_t r=0;
    if(t&1u) r|=~a&~b;
    if(t&2u) r|=~a&b;
    if(t&4u) r|=a&~b;
    if(t&8u) r|=a&b;
    return r;
}
static uint8_t lut2_scalar(uint8_t a,uint8_t b,uint8_t t) {
    unsigned index=((unsigned)(a&1u)<<1)|(unsigned)(b&1u);
    return (uint8_t)((t>>index)&1u);
}
typedef struct { uint64_t a[4],b[4],op0,op1,out[4]; } tile;

/* One bit in each 64-bit plane is one independent four-bit datapath. */
static inline void alu_bs(const uint64_t a[4],const uint64_t b[4],
                          uint64_t op0,uint64_t op1,uint64_t out[4]) {
    uint64_t add[4],xr[4],an[4],orr[4],carry=0;
    for(unsigned k=0;k<4;k++) {
        uint64_t p=lut2(a[k],b[k],0x6),g=lut2(a[k],b[k],0x8);
        uint64_t pc=lut2(p,carry,0x8);
        add[k]=lut2(p,carry,0x6);
        carry=lut2(g,pc,0xE);
        xr[k]=p; an[k]=g; orr[k]=lut2(a[k],b[k],0xE);
    }
    const uint64_t z=0;
    uint64_t n0=lut2(op0,z,0x3),n1=lut2(op1,z,0x3);
    uint64_t d0=lut2(n1,n0,0x8),d1=lut2(n1,op0,0x8);
    uint64_t d2=lut2(op1,n0,0x8),d3=lut2(op1,op0,0x8);
    for(unsigned k=0;k<4;k++) {
        uint64_t t0=lut2(d0,add[k],0x8),t1=lut2(d1,xr[k],0x8);
        uint64_t t2=lut2(d2,an[k],0x8),t3=lut2(d3,orr[k],0x8);
        out[k]=lut2(lut2(t0,t1,0xE),lut2(t2,t3,0xE),0xE);
    }
}
static uint8_t refalu(uint8_t a,uint8_t b,uint8_t op) {
    switch(op&3u) {
        case 0:return (uint8_t)((a+b)&15u);
        case 1:return (uint8_t)((a^b)&15u);
        case 2:return (uint8_t)((a&b)&15u);
        default:return (uint8_t)((a|b)&15u);
    }
}
static uint8_t gatealu(uint8_t a,uint8_t b,uint8_t op) {
    uint64_t ap[4],bp[4],o[4]; uint8_t r=0;
    for(unsigned k=0;k<4;k++){ap[k]=(a>>k)&1u;bp[k]=(b>>k)&1u;}
    alu_bs(ap,bp,op&1u,(op>>1)&1u,o);
    for(unsigned k=0;k<4;k++)r|=(uint8_t)((o[k]&1u)<<k);
    return r;
}
static int check_gates(void) {
    for(unsigned t=0;t<16;t++) {
        uint64_t a=0,b=0;
        for(unsigned lane=0;lane<64;lane++) {
            unsigned av=lane&1u,bv=(lane>>1)&1u;
            if(av)a|=UINT64_C(1)<<lane;
            if(bv)b|=UINT64_C(1)<<lane;
            if(lut2_scalar((uint8_t)av,(uint8_t)bv,(uint8_t)t)!=((t>>((av<<1)|bv))&1u))return 0;
        }
        uint64_t q=lut2(a,b,(uint8_t)t);
        for(unsigned lane=0;lane<64;lane++) {
            unsigned want=(t>>(((lane&1u)<<1)|((lane>>1)&1u)))&1u;
            if(((q>>lane)&1u)!=want)return 0;
        }
    }
    for(unsigned base=0;base<1024;base+=64) {
        uint64_t a[4]={0},b[4]={0},o[4],op0=0,op1=0;
        for(unsigned lane=0;lane<64;lane++) {
            unsigned x=base+lane,op=x/256u,av=(x/16u)&15u,bv=x&15u;
            for(unsigned k=0;k<4;k++) {
                if((av>>k)&1u)a[k]|=UINT64_C(1)<<lane;
                if((bv>>k)&1u)b[k]|=UINT64_C(1)<<lane;
            }
            if(op&1u)op0|=UINT64_C(1)<<lane;
            if(op&2u)op1|=UINT64_C(1)<<lane;
        }
        alu_bs(a,b,op0,op1,o);
        for(unsigned lane=0;lane<64;lane++) {
            unsigned x=base+lane,op=x/256u,av=(x/16u)&15u,bv=x&15u;
            uint8_t got=0;
            for(unsigned k=0;k<4;k++)got|=(uint8_t)(((o[k]>>lane)&1u)<<k);
            if(got!=refalu((uint8_t)av,(uint8_t)bv,(uint8_t)op))return 0;
        }
    }
    return 1;
}

/* MF4-0: four 4-bit registers, 16-bit instruction words and a tiny ISA. */
enum { ADD=0,XOR=1,AND=2,OR=3,MOVI=4,JZ=5,JMP=6,HALT=15 };
typedef struct { uint8_t r[4],pc,halt;unsigned retired; } cpu;
static uint16_t ia(unsigned op,unsigned rd,unsigned ra,unsigned rb) {
    return (uint16_t)((op<<12)|(rd<<10)|(ra<<8)|(rb<<6));
}
static uint16_t im(unsigned rd,unsigned v){return (uint16_t)((MOVI<<12)|(rd<<10)|(v&15u));}
static uint16_t iz(unsigned r,unsigned pc){return (uint16_t)((JZ<<12)|(r<<10)|(pc&15u));}
static uint16_t ij(unsigned pc){return (uint16_t)((JMP<<12)|(pc&15u));}
static int run_cpu(cpu *c,const uint16_t *p,size_t n,int gates) {
    unsigned guard=128;
    while(!c->halt&&guard--) {
        if(c->pc>=n)return 0;
        uint16_t w=p[c->pc++];unsigned op=w>>12,rd=(w>>10)&3u;
        unsigned ra=(w>>8)&3u,rb=(w>>6)&3u;
        switch(op) {
            case ADD:case XOR:case AND:case OR:
                c->r[rd]=gates?gatealu(c->r[ra],c->r[rb],(uint8_t)op):
                                refalu(c->r[ra],c->r[rb],(uint8_t)op);break;
            case MOVI:c->r[rd]=(uint8_t)(w&15u);break;
            case JZ:if(c->r[rd]==0)c->pc=(uint8_t)(w&15u);break;
            case JMP:c->pc=(uint8_t)(w&15u);break;
            case HALT:c->halt=1;break;
            default:return 0;
        }
        c->retired++;
    }
    return c->halt!=0;
}
static int check_cpu(void) {
    const uint16_t p[]={im(0,3),im(1,1),ia(ADD,0,0,1),im(2,0),iz(2,6),
        im(3,15),ia(XOR,3,0,1),im(2,1),iz(2,10),ia(AND,3,3,1),
        ia(OR,2,3,1),ij(13),im(3,15),(uint16_t)(HALT<<12)};
    cpu a={{0},0,0,0},b={{0},0,0,0};
    size_t n=sizeof(p)/sizeof(p[0]);
    if(!run_cpu(&a,p,n,0)||!run_cpu(&b,p,n,1))return 0;
    return !memcmp(a.r,b.r,4)&&a.pc==b.pc&&a.retired==b.retired&&
           a.r[0]==4&&a.r[1]==1&&a.r[2]==1&&a.r[3]==1;
}
static double now_ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (double)t.tv_sec*1e9+t.tv_nsec;}
static int cmpd(const void *a,const void *b){double x=*(const double*)a,y=*(const double*)b;return (x>y)-(x<y);}
static uint64_t hash8(const uint8_t *p,size_t n){uint64_t h=UINT64_C(1469598103934665603);for(size_t i=0;i<n;i++){h^=p[i];h*=UINT64_C(1099511628211);}return h;}
static NOINLINE void scalar_run(const uint8_t *a,const uint8_t *b,const uint8_t *op,uint8_t *o,size_t n){
    for(size_t i=0;i<n;i++)o[i]=refalu(a[i],b[i],op[i]);
}
static NOINLINE void bitslice_run(tile *t,size_t n){
    for(size_t i=0;i<n;i++)alu_bs(t[i].a,t[i].b,t[i].op0,t[i].op1,t[i].out);
}

/* Stable index-based input generation lets independent runners compute disjoint
 * shards without coordinating PRNG state. */
static uint32_t fp4_sample(uint64_t index, uint32_t seed, uint32_t salt) {
    uint32_t x = (uint32_t)index ^ (uint32_t)(index >> 32) ^ seed ^ salt;
    x ^= x >> 16; x *= UINT32_C(0x7feb352d);
    x ^= x >> 15; x *= UINT32_C(0x846ca68b);
    x ^= x >> 16;
    return x;
}

/* Exported by the shared-library build and used by the authenticated worker
 * service. mode 0 evaluates all 16 LUT2 descriptors; mode 1 executes the
 * composed four-bit add/XOR/AND/OR ALU. Output is deterministic by index. */
int matrixflow_fp4_compute_shard(uint64_t start, size_t count, uint32_t seed,
                                 unsigned repetitions, unsigned mode,
                                 uint8_t *output, double *elapsed_seconds) {
    if (!count || count > 1048576u || repetitions < 1u || repetitions > 4096u ||
        mode > 1u || !output || !elapsed_seconds ||
        start > UINT64_MAX - (uint64_t)count) return -1;
    const size_t tile_count = (count + 63u) / 64u;
    tile *tiles = (tile *)calloc(tile_count, sizeof(tile));
    if (!tiles) return -2;

    for (size_t i = 0; i < count; ++i) {
        const uint64_t index = start + (uint64_t)i;
        const uint32_t av = fp4_sample(index, seed, UINT32_C(0x243f6a88));
        const uint32_t bv = fp4_sample(index, seed, UINT32_C(0x85a308d3));
        const uint32_t ov = fp4_sample(index, seed, UINT32_C(0x13198a2e));
        const size_t q = i / 64u;
        const unsigned lane = (unsigned)(i % 64u);
        const uint64_t bit = UINT64_C(1) << lane;
        if (mode == 0u) {
            if (av & 1u) tiles[q].a[0] |= bit;
            if (bv & 1u) tiles[q].b[0] |= bit;
        } else {
            const unsigned a4 = av & 15u, b4 = bv & 15u, op = ov & 3u;
            for (unsigned k = 0; k < 4; ++k) {
                if ((a4 >> k) & 1u) tiles[q].a[k] |= bit;
                if ((b4 >> k) & 1u) tiles[q].b[k] |= bit;
            }
            if (op & 1u) tiles[q].op0 |= bit;
            if (op & 2u) tiles[q].op1 |= bit;
        }
    }

    const double started = now_ns();
    if (mode == 0u) {
        for (unsigned repeat = 0; repeat < repetitions; ++repeat) {
            memset(output, 0, count * 2u);
            for (size_t q = 0; q < tile_count; ++q) {
                for (unsigned truth = 0; truth < 16; ++truth) {
                    const uint64_t value = lut2(tiles[q].a[0], tiles[q].b[0],
                                                (uint8_t)truth);
                    for (unsigned lane = 0; lane < 64; ++lane) {
                        const size_t i = q * 64u + lane;
                        if (i >= count) break;
                        if ((value >> lane) & 1u) {
                            if (truth < 8u) output[2u * i] |= (uint8_t)(1u << truth);
                            else output[2u * i + 1u] |= (uint8_t)(1u << (truth - 8u));
                        }
                    }
                }
            }
        }
    } else {
        for (unsigned repeat = 0; repeat < repetitions; ++repeat) {
            bitslice_run(tiles, tile_count);
            for (size_t i = 0; i < count; ++i) {
                const size_t q = i / 64u;
                const unsigned lane = (unsigned)(i % 64u);
                uint8_t value = 0;
                for (unsigned k = 0; k < 4; ++k)
                    value |= (uint8_t)(((tiles[q].out[k] >> lane) & 1u) << k);
                output[i] = value;
            }
        }
    }
    *elapsed_seconds = (now_ns() - started) / 1.0e9;
    free(tiles);
    return 0;
}

static void pack(tile *t,size_t nt,const uint8_t *a,const uint8_t *b,const uint8_t *op,size_t n){
    memset(t,0,nt*sizeof(*t));
    for(size_t i=0;i<n;i++){size_t q=i/64u;unsigned lane=(unsigned)(i%64u);uint64_t m=UINT64_C(1)<<lane;
        for(unsigned k=0;k<4;k++){if((a[i]>>k)&1u)t[q].a[k]|=m;if((b[i]>>k)&1u)t[q].b[k]|=m;}
        if(op[i]&1u)t[q].op0|=m;
        if(op[i]&2u)t[q].op1|=m;
    }
}
static void unpack(const tile *t,uint8_t *o,size_t n){
    for(size_t i=0;i<n;i++){size_t q=i/64u;unsigned lane=(unsigned)(i%64u);uint8_t v=0;
        for(unsigned k=0;k<4;k++)v|=(uint8_t)(((t[q].out[k]>>lane)&1u)<<k);
        o[i]=v;
    }
}
static double bench_scalar(const uint8_t *a,const uint8_t *b,const uint8_t *op,uint8_t *o,size_t n,
    unsigned ms,unsigned reps,double *lo,double *hi,unsigned long long *passes_out){
    double cal[5],times[15];unsigned long long passes;for(unsigned i=0;i<5;i++){double s=now_ns();scalar_run(a,b,op,o,n);cal[i]=now_ns()-s;}
    qsort(cal,5,sizeof(double),cmpd);passes=(unsigned long long)((double)ms*1e6/(cal[2]>1?cal[2]:1));if(!passes)passes=1;
    for(unsigned r=0;r<reps;r++){double s=now_ns();for(unsigned long long p=0;p<passes;p++)scalar_run(a,b,op,o,n);times[r]=now_ns()-s;}
    qsort(times,reps,sizeof(double),cmpd);*lo=times[0];*hi=times[reps-1];*passes_out=passes;return times[reps/2];
}
static double bench_bs(tile *t,size_t nt,unsigned ms,unsigned reps,double *lo,double *hi,unsigned long long *passes_out){
    double cal[5],times[15];unsigned long long passes;for(unsigned i=0;i<5;i++){double s=now_ns();bitslice_run(t,nt);cal[i]=now_ns()-s;}
    qsort(cal,5,sizeof(double),cmpd);passes=(unsigned long long)((double)ms*1e6/(cal[2]>1?cal[2]:1));if(!passes)passes=1;
    for(unsigned r=0;r<reps;r++){double s=now_ns();for(unsigned long long p=0;p<passes;p++)bitslice_run(t,nt);times[r]=now_ns()-s;}
    qsort(times,reps,sizeof(double),cmpd);*lo=times[0];*hi=times[reps-1];*passes_out=passes;return times[reps/2];
}
static int benchmark(unsigned ms,unsigned reps){
    const size_t sizes[]={4096,16384,65536,262144,1048576,4194304};
    for(size_t z=0;z<sizeof(sizes)/sizeof(sizes[0]);z++){
        size_t logical=sizes[z],n=logical/4u,nt=(n+63u)/64u,packed=nt*sizeof(tile);
        uint8_t *a=malloc(n),*b=malloc(n),*op=malloc(n),*os=malloc(n),*ob=malloc(n);
        tile *t=calloc(nt,sizeof(tile));uint32_t x=0x6d2b79f5u;
        if(!a||!b||!op||!os||!ob||!t)return 0;
        for(size_t i=0;i<n;i++){x^=x<<13;x^=x>>17;x^=x<<5;a[i]=(uint8_t)(x&15u);
            x^=x<<13;x^=x>>17;x^=x<<5;b[i]=(uint8_t)(x&15u);
            x^=x<<13;x^=x>>17;x^=x<<5;op[i]=(uint8_t)(x&3u);}
        pack(t,nt,a,b,op,n);scalar_run(a,b,op,os,n);bitslice_run(t,nt);unpack(t,ob,n);
        if(memcmp(os,ob,n))return 0;
        uint64_t h=hash8(os,n);
        if(hash8(ob,n)!=h)return 0;
        double lo,hi,med;unsigned long long passes;
        med=bench_scalar(a,b,op,os,n,ms,reps,&lo,&hi,&passes);
        printf("{\"type\":\"bench\",\"backend\":\"scalar_reference\",\"logical_input_bytes\":%zu,\"lanes\":%zu,\"resident_bytes\":%zu,\"passes\":%llu,\"median_ns\":%.0f,\"min_ns\":%.0f,\"max_ns\":%.0f,\"lane_ops_s\":%.3f,\"checksum\":\"%016" PRIx64 "\"}\n",logical,n,logical,passes,med,lo,hi,(double)n*passes/(med/1e9),h);
        med=bench_bs(t,nt,ms,reps,&lo,&hi,&passes);unpack(t,ob,n);
        if(hash8(ob,n)!=h)return 0;
        printf("{\"type\":\"bench\",\"backend\":\"fp4_lut2_bitsliced64\",\"logical_input_bytes\":%zu,\"lanes\":%zu,\"resident_bytes\":%zu,\"passes\":%llu,\"median_ns\":%.0f,\"min_ns\":%.0f,\"max_ns\":%.0f,\"lane_ops_s\":%.3f,\"checksum\":\"%016" PRIx64 "\"}\n",logical,n,packed,passes,med,lo,hi,(double)n*passes/(med/1e9),h);
        free(a);free(b);free(op);free(os);free(ob);free(t);
    }return 1;
}
#ifndef MATRIXFLOW_FP4_LIBRARY
int main(int argc,char **argv){
    unsigned ms=20,reps=7;
    for(int i=1;i<argc;i++){if(!strcmp(argv[i],"--target-ms")&&i+1<argc)ms=(unsigned)strtoul(argv[++i],0,10);
        else if(!strcmp(argv[i],"--repeats")&&i+1<argc)reps=(unsigned)strtoul(argv[++i],0,10);
        else return 2;}
    if(ms<5||ms>1000||reps<3||reps>15||!(reps&1u))return 2;
    printf("{\"type\":\"header\",\"schema\":\"matrixflow-fp4-logic-fabric-v1\",\"gate_encoding\":\"4-bit LUT2 truth table; index=(A<<1)|B\",\"tile_lanes\":64,\"target_ms\":%u,\"repeats\":%u}\n",ms,reps);
    if(!check_gates()){fprintf(stderr,"gate/ALU exhaustive test failed\n");return 1;}
    puts("{\"type\":\"correctness\",\"test\":\"16_LUT2_functions_and_exhaustive_4bit_ALU\",\"cases\":1024,\"status\":\"PASS\"}");
    if(!check_cpu()){fprintf(stderr,"MF4-0 CPU check failed\n");return 1;}
    puts("{\"type\":\"cpu\",\"core\":\"MF4-0\",\"registers\":4,\"data_bits\":4,\"instruction_bits\":16,\"isa\":\"MOVI ADD XOR AND OR JZ JMP HALT\",\"gate_alu_matches_reference\":true,\"status\":\"PASS\"}");
    return benchmark(ms,reps)?0:1;
}
#endif /* MATRIXFLOW_FP4_LIBRARY */
