#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <inttypes.h>

#define MASK UINT64_C(0x0f0f0f0f0f0f0f0f)
static const size_t working_sets[] = {256u<<10, 1u<<20, 4u<<20, 16u<<20, 64u<<20};
static const size_t tile_sizes[] = {4u<<10, 16u<<10, 64u<<10, 256u<<10, 1u<<20, 4u<<20};

static double now_s(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) return 0.0;
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}
static uint8_t scalar_lut2(uint8_t a, uint8_t b, uint8_t truth) {
    uint8_t out = 0;
    for (unsigned lane = 0; lane < 2; ++lane) {
        unsigned av = (a >> (lane * 4u)) & 15u;
        unsigned bv = (b >> (lane * 4u)) & 15u;
        unsigned value = 0;
        for (unsigned bit = 0; bit < 4; ++bit) {
            unsigned index = (((av >> bit) & 1u) << 1) | ((bv >> bit) & 1u);
            value |= ((truth >> index) & 1u) << bit;
        }
        out |= (uint8_t)(value << (lane * 4u));
    }
    return out;
}
/* Four independent minterms implement the same 2-input truth table in both FP4 nibbles. */
/* Compile each 4-bit truth-table descriptor to a minimal Boolean expression.
   Every byte contains two independent FP4 bit lanes; bitwise byte operations
   therefore apply the same gate to both nibbles without lane translation. */
static inline uint8_t packed_lut2(uint8_t a,uint8_t b,uint8_t truth) {
    switch(truth&15u) {
        case 0x0u: return 0x00u;
        case 0x1u: return (uint8_t)~(a|b);
        case 0x2u: return (uint8_t)(~a&b);
        case 0x3u: return (uint8_t)~a;
        case 0x4u: return (uint8_t)(a&~b);
        case 0x5u: return (uint8_t)~b;
        case 0x6u: return (uint8_t)(a^b);
        case 0x7u: return (uint8_t)~(a&b);
        case 0x8u: return (uint8_t)(a&b);
        case 0x9u: return (uint8_t)~(a^b);
        case 0xAu: return b;
        case 0xBu: return (uint8_t)(~a|b);
        case 0xCu: return a;
        case 0xDu: return (uint8_t)(a|~b);
        case 0xEu: return (uint8_t)(a|b);
        default: return 0xFFu;
    }
}
/* Four-bit carry-lookahead assembled from packed XOR/AND LUT2 gates.
   Each byte contains two independent FP4 lanes; 0xEE prevents cross-lane carry. */
static uint8_t packed_adder_byte(uint8_t a,uint8_t b) {
    uint8_t propagate=(uint8_t)(a^b); /* LUT2 descriptor 0x6 */
    uint8_t generate=(uint8_t)(a&b); /* LUT2 descriptor 0x8 */
    uint8_t carry=(uint8_t)((generate<<1)&0xEEu);
    carry|=(uint8_t)(((propagate&carry)<<1)&0xEEu);
    carry|=(uint8_t)(((propagate&carry)<<1)&0xEEu);
    return (uint8_t)(propagate^carry);
}
static int check_composed_adder(void) {
    for(unsigned a=0;a<256;a++) for(unsigned b=0;b<256;b++) {
        uint8_t want=(uint8_t)((((a&15u)+(b&15u))&15u) |
                         (((((a>>4)+(b>>4))&15u))<<4));
        if(packed_adder_byte((uint8_t)a,(uint8_t)b)!=want) return 0;
    }
    return 1;
}
/* Reuse the packed LUT2 primitive directly for bitwise ALU operations. */
/* Lower the four ALU descriptors to their minimal byte-wide gate expressions. */
static uint8_t packed_alu_gate(uint8_t a,uint8_t b,unsigned op) {
    if(op==0u) return packed_adder_byte(a,b);
    if(op==1u) return (uint8_t)(a^b);
    if(op==2u) return (uint8_t)(a&b);
    return (uint8_t)(a|b);
}
static uint8_t packed_alu_native(uint8_t a,uint8_t b,unsigned op) {
    if(op==1u) return (uint8_t)(a^b);
    if(op==2u) return (uint8_t)(a&b);
    if(op==3u) return (uint8_t)(a|b);
    uint8_t out=0;
    for(unsigned lane=0;lane<2;lane++) {
        uint8_t av=(uint8_t)((a>>(lane*4u))&15u);
        uint8_t bv=(uint8_t)((b>>(lane*4u))&15u);
        uint8_t value=(uint8_t)((av+bv)&15u);
        out|=(uint8_t)(value<<(lane*4u));
    }
    return out;
}
/* 4-bit two-source multiplexer built from LUT2 AND/OR descriptors.
   The two selector bits choose independently for the low and high FP4 lanes. */
static uint8_t packed_mux4(uint8_t a,uint8_t b,uint8_t selector) {
    uint8_t mask=(uint8_t)(((selector&1u)?0x0Fu:0u)|((selector&2u)?0xF0u:0u));
    uint8_t left=packed_lut2(a,mask,0x4u);
    uint8_t right=packed_lut2(b,mask,0x8u);
    return packed_lut2(left,right,0xEu);
}
/* Return one selector bit per FP4 lane: choose A when A < B, else B. */
static uint8_t packed_less_selector(uint8_t a,uint8_t b) {
    uint8_t selector=0;
    for(unsigned lane=0;lane<2;lane++) {
        unsigned av=(a>>(lane*4u))&15u;
        unsigned bv=(b>>(lane*4u))&15u;
        unsigned equal=1u, less=0u;
        for(int bit=3;bit>=0;bit--) {
            unsigned abit=(av>>(unsigned)bit)&1u;
            unsigned bbit=(bv>>(unsigned)bit)&1u;
            unsigned first_diff=equal & (abit^1u) & bbit;
            less |= first_diff;
            equal &= (abit^bbit)^1u;
        }
        selector |= (uint8_t)((less&1u)<<lane);
    }
    return selector;
}
static uint8_t packed_compare_flags(uint8_t a,uint8_t b) {
    uint8_t flags=0;
    for(unsigned lane=0;lane<2;lane++) {
        unsigned av=(a>>(lane*4u))&15u;
        unsigned bv=(b>>(lane*4u))&15u;
        unsigned code=(av<bv)?1u:((av==bv)?2u:4u);
        flags |= (uint8_t)(code<<(lane*4u));
    }
    return flags;
}
static int check_composed_compare(void) {
    for(unsigned a=0;a<256;a++) for(unsigned b=0;b<256;b++) {
        uint8_t flags=packed_compare_flags((uint8_t)a,(uint8_t)b);
        uint8_t want=0;
        for(unsigned lane=0;lane<2;lane++) {
            unsigned av=(a>>(lane*4u))&15u, bv=(b>>(lane*4u))&15u;
            unsigned code=(av<bv)?1u:((av==bv)?2u:4u);
            want |= (uint8_t)(code<<(lane*4u));
        }
        if(flags!=want) return 0;
        uint8_t selector=packed_less_selector((uint8_t)a,(uint8_t)b);
        for(unsigned lane=0;lane<2;lane++) {
            unsigned av=(a>>(lane*4u))&15u, bv=(b>>(lane*4u))&15u;
            if(((selector>>lane)&1u)!=(unsigned)(av<bv)) return 0;
        }
    }
    return 1;
}
/* Three-stage composed circuit: ADD4 -> unsigned compare -> conditional mux.
   Each FP4 lane independently selects the sum when A < B, otherwise B. */
static uint8_t packed_add_compare_select(uint8_t a,uint8_t b) {
    uint8_t sum=packed_alu_gate(a,b,0u);
    uint8_t selector=packed_less_selector(a,b);
    return packed_mux4(b,sum,selector);
}
static int check_composed_control_circuit(void) {
    for(unsigned a=0;a<256;a++) for(unsigned b=0;b<256;b++) {
        uint8_t got=packed_add_compare_select((uint8_t)a,(uint8_t)b), want=0;
        for(unsigned lane=0;lane<2;lane++) {
            unsigned av=(a>>(lane*4u))&15u, bv=(b>>(lane*4u))&15u;
            unsigned sum=(av+bv)&15u;
            unsigned value=(av<bv)?sum:bv;
            want |= (uint8_t)(value<<(lane*4u));
        }
        if(got!=want) return 0;
    }
    return 1;
}
static int check_composed_mux4(void) {
    for(unsigned selector=0;selector<4;selector++)
        for(unsigned a=0;a<256;a++) for(unsigned b=0;b<256;b++) {
            uint8_t want=(uint8_t)(((selector&1u)?(b&15u):(a&15u)) |
                              (((selector&2u)?(b>>4):(a>>4))<<4));
            if(packed_mux4((uint8_t)a,(uint8_t)b,(uint8_t)selector)!=want) return 0;
        }
    return 1;
}
/* Independent 2-bit opcode per FP4 lane, selected through a two-level 4:1 mux tree.
   Opcode 0=ADD4, 1=XOR4, 2=AND4, 3=OR4. */
static uint8_t packed_alu_configurable(uint8_t a,uint8_t b,uint8_t opcodes) {
    uint8_t add=packed_alu_gate(a,b,0u);
    uint8_t xorr=packed_alu_gate(a,b,1u);
    uint8_t andd=packed_alu_gate(a,b,2u);
    uint8_t orr=packed_alu_gate(a,b,3u);
    uint8_t low_sel=(uint8_t)((opcodes&1u)|((opcodes>>1)&2u));
    uint8_t high_sel=(uint8_t)(((opcodes>>1)&1u)|((opcodes>>2)&2u));
    uint8_t lower=packed_mux4(add,xorr,low_sel);
    uint8_t upper=packed_mux4(andd,orr,low_sel);
    return packed_mux4(lower,upper,high_sel);
}
static int check_configurable_alu(void) {
    for(unsigned ops=0;ops<16;ops++)
        for(unsigned a=0;a<256;a++) for(unsigned b=0;b<256;b++) {
            uint8_t got=packed_alu_configurable((uint8_t)a,(uint8_t)b,(uint8_t)ops);
            uint8_t want=0;
            for(unsigned lane=0;lane<2;lane++) {
                unsigned av=(a>>(lane*4u))&15u, bv=(b>>(lane*4u))&15u;
                unsigned op=(ops>>(lane*2u))&3u, value=0;
                if(op==0u) value=(av+bv)&15u;
                else if(op==1u) value=av^bv;
                else if(op==2u) value=av&bv;
                else value=av|bv;
                want|=(uint8_t)(value<<(lane*4u));
            }
            if(got!=want) return 0;
        }
    return 1;
}
static int check_composed_alu(void) {
    for(unsigned op=0;op<4;op++)
        for(unsigned a=0;a<256;a++) for(unsigned b=0;b<256;b++)
            if(packed_alu_gate((uint8_t)a,(uint8_t)b,op)!=
               packed_alu_native((uint8_t)a,(uint8_t)b,op)) return 0;
    return 1;
}
static uint64_t checksum(const uint8_t *p, size_t n) {
    uint64_t h = UINT64_C(1469598103934665603);
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= UINT64_C(1099511628211); }
    return h;
}
static int exhaustive(void) {
    for (unsigned truth = 0; truth < 16; ++truth)
        for (unsigned a = 0; a < 256; ++a)
            for (unsigned b = 0; b < 256; ++b)
                if (scalar_lut2((uint8_t)a,(uint8_t)b,(uint8_t)truth) !=
                    packed_lut2((uint8_t)a,(uint8_t)b,(uint8_t)truth)) return 0;
    return 1;
}
static void flat_pipeline(const uint8_t *a,const uint8_t *b,const uint8_t *c,
                          uint8_t *t1,uint8_t *t2,uint8_t *out,size_t n) {
    for(size_t i=0;i<n;i++) t1[i]=packed_lut2(a[i],b[i],0x6u);
    for(size_t i=0;i<n;i++) t2[i]=packed_lut2(t1[i],c[i],0x9u);
    for(size_t i=0;i<n;i++) out[i]=packed_lut2(t2[i],b[i],0xEu);
}
static void blocked_pipeline(const uint8_t *a,const uint8_t *b,const uint8_t *c,
                            uint8_t *t1,uint8_t *t2,uint8_t *out,size_t n,size_t tile) {
    for(size_t base=0;base<n;base+=tile) {
        size_t end=base+tile; if(end>n) end=n;
        for(size_t i=base;i<end;i++) t1[i]=packed_lut2(a[i],b[i],0x6u);
        for(size_t i=base;i<end;i++) t2[i]=packed_lut2(t1[i],c[i],0x9u);
        for(size_t i=base;i<end;i++) out[i]=packed_lut2(t2[i],b[i],0xEu);
    }
}
static void tiled_pipeline(const uint8_t *a,const uint8_t *b,const uint8_t *c,
                           uint8_t *out,size_t n,size_t tile) {
    for(size_t base=0;base<n;base+=tile) {
        size_t end=base+tile; if(end>n) end=n;
        for(size_t i=base;i<end;i++) {
            uint8_t x=packed_lut2(a[i],b[i],0x6u);
            uint8_t y=packed_lut2(x,c[i],0x9u);
            out[i]=packed_lut2(y,b[i],0xEu);
        }
    }
}
static void sort7(double v[7]) {
    for(unsigned i=1;i<7;i++) { double x=v[i]; unsigned j=i; while(j>0 && v[j-1]>x){v[j]=v[j-1];j--;} v[j]=x; }
}
static double median7(double v[7]) { sort7(v); return v[3]; }
static uint32_t next_rng(uint32_t *s) {
    *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; return *s;
}
/* Candidate fast path: two independent masked byte additions, one per FP4 lane. */
static uint8_t packed_adder_byte_arithmetic(uint8_t a,uint8_t b) {
    uint8_t low=(uint8_t)((a&0x0Fu)+(b&0x0Fu));
    uint8_t high=(uint8_t)((a&0xF0u)+(b&0xF0u));
    return (uint8_t)((low&0x0Fu)|(high&0xF0u));
}
static int run_add4_candidate_bench(void) {
    static const size_t sizes[]={256u<<10,4u<<20,16u<<20};
    for(size_t z=0;z<sizeof(sizes)/sizeof(sizes[0]);z++) {
        size_t n=sizes[z];
        uint8_t *a=malloc(n),*b=malloc(n),*gate=malloc(n),*candidate=malloc(n);
        if(!a||!b||!gate||!candidate) return 0;
        uint32_t rng=0x6d2b79f5u^(uint32_t)n;
        for(size_t i=0;i<n;i++){a[i]=(uint8_t)next_rng(&rng);b[i]=(uint8_t)next_rng(&rng);}
        for(size_t i=0;i<n;i++){gate[i]=packed_adder_byte(a[i],b[i]);candidate[i]=packed_adder_byte_arithmetic(a[i],b[i]);}
        if(memcmp(gate,candidate,n)!=0) return 0;
        double gs[7],cs[7];
        uint32_t order_rng=0x243f6a88u^(uint32_t)n;
        for(unsigned rep=0;rep<7;rep++) {
            unsigned first=next_rng(&order_rng)&1u;
            for(unsigned k=0;k<2;k++) {
                unsigned which=(first+k)&1u;
                double start=now_s();
                if(which==0u) for(size_t i=0;i<n;i++) gate[i]=packed_adder_byte(a[i],b[i]);
                else for(size_t i=0;i<n;i++) candidate[i]=packed_adder_byte_arithmetic(a[i],b[i]);
                double elapsed=now_s()-start;
                if(which==0u) gs[rep]=elapsed; else cs[rep]=elapsed;
            }
        }
        if(memcmp(gate,candidate,n)!=0 || checksum(gate,n)!=checksum(candidate,n)) return 0;
        double gm=median7(gs),cm=median7(cs);
        printf("{\"type\":\"add4_candidate\",\"working_set_bytes\":%zu,\"repetitions\":7,\"order\":\"randomized\",\"gate_ms\":%.6f,\"candidate_ms\":%.6f,\"candidate_speedup\":%.4f,\"checksum\":\"%016" PRIx64 "\"}\n",
               n,gm*1000.0,cm*1000.0,gm/cm,checksum(gate,n));
        free(a);free(b);free(gate);free(candidate);
    }
    return 1;
}
static int run_alu_bench(void) {
    static const size_t sizes[]={256u<<10,4u<<20,16u<<20};
    static const char *names[]={"ADD4","XOR4","AND4","OR4"};
    for(size_t z=0;z<sizeof(sizes)/sizeof(sizes[0]);z++) {
        size_t n=sizes[z];
        uint8_t *a=malloc(n),*b=malloc(n),*gate=malloc(n),*native=malloc(n);
        if(!a||!b||!gate||!native) return 0;
        uint32_t rng=0x31415926u^(uint32_t)n;
        for(size_t i=0;i<n;i++) {
            a[i]=(uint8_t)next_rng(&rng);
            b[i]=(uint8_t)next_rng(&rng);
        }
        for(unsigned op=0;op<4;op++) {
            double gs[7],ns[7];
            for(size_t i=0;i<n;i++) {
                gate[i]=packed_alu_gate(a[i],b[i],op);
                native[i]=packed_alu_native(a[i],b[i],op);
            }
            if(memcmp(gate,native,n)!=0) return 0;
            uint32_t order_rng=0xa5a5a5a5u^(uint32_t)n^(op*0x9e3779b9u);
            for(unsigned rep=0;rep<7;rep++) {
                unsigned first=next_rng(&order_rng)&1u;
                for(unsigned k=0;k<2;k++) {
                    unsigned which=(first+k)&1u;
                    double s=now_s();
                    if(which==0u) for(size_t i=0;i<n;i++) gate[i]=packed_alu_gate(a[i],b[i],op);
                    else for(size_t i=0;i<n;i++) native[i]=packed_alu_native(a[i],b[i],op);
                    double elapsed=now_s()-s;
                    if(which==0u) gs[rep]=elapsed; else ns[rep]=elapsed;
                }
            }
            if(memcmp(gate,native,n)!=0 || checksum(gate,n)!=checksum(native,n)) return 0;
            double g=median7(gs),v=median7(ns);
            printf("{\"type\":\"alu_bench\",\"op\":\"%s\",\"working_set_bytes\":%zu,\"repetitions\":7,\"order\":\"randomized\",\"gate_ms\":%.6f,\"native_ms\":%.6f,\"gate_speedup\":%.4f,\"checksum\":\"%016" PRIx64 "\"}\n",
                   names[op],n,g*1000.0,v*1000.0,v/g,checksum(gate,n));
        }
        free(a);free(b);free(gate);free(native);
    }
    return 1;
}

int main(void) {
    if(!exhaustive()) { fprintf(stderr,"exhaustive LUT test failed\n"); return 1; }
    if(!check_composed_adder()) { fprintf(stderr,"composed FP4 adder failed\n"); return 1; }
    if(!check_composed_alu()) { fprintf(stderr,"composed FP4 ALU failed\n"); return 1; }
    if(!check_configurable_alu()) { fprintf(stderr,"configurable FP4 ALU failed\n"); return 1; }
    if(!check_composed_mux4()) { fprintf(stderr,"composed FP4 mux failed\n"); return 1; }
    if(!check_composed_compare()) { fprintf(stderr,"composed FP4 comparator failed\n"); return 1; }
    if(!check_composed_control_circuit()) { fprintf(stderr,"composed FP4 control circuit failed\n"); return 1; }
    puts("{\"type\":\"correctness\",\"status\":\"PASS\",\"truth_tables\":16,\"input_pairs\":65536,\"packed_lanes\":2,\"composed_adder_pairs\":65536,\"alu_ops\":4,\"alu_input_pairs\":262144,\"mux4_cases\":262144,\"compare_pairs\":65536,\"control_circuit_pairs\":65536,\"configurable_alu_cases\":1048576}");
    if(!run_alu_bench()) { fprintf(stderr,"FP4 ALU benchmark validation failed\n"); return 4; }
    if(!run_add4_candidate_bench()) { fprintf(stderr,"FP4 ADD4 candidate benchmark validation failed\n"); return 5; }
    for(size_t z=0;z<sizeof(working_sets)/sizeof(working_sets[0]);z++) {
        size_t n=working_sets[z];
        uint8_t *a=malloc(n),*b=malloc(n),*c=malloc(n),*t1=malloc(n),*t2=malloc(n),*flat=malloc(n),*blocked=malloc(n),*tiled=malloc(n);
        uint32_t rng=0x9e3779b9u;
        if(!a||!b||!c||!t1||!t2||!flat||!blocked||!tiled) return 2;
        for(size_t i=0;i<n;i++){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;a[i]=(uint8_t)rng;
            rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;b[i]=(uint8_t)rng;
            rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;c[i]=(uint8_t)rng;}
        /* Warm each strategy once, then randomize order across seven measured rounds. */
        flat_pipeline(a,b,c,t1,t2,flat,n);
        uint64_t flat_hash=checksum(flat,n);
        uint32_t order_rng=0x7f4a7c15u ^ (uint32_t)n;
        for(size_t q=0;q<sizeof(tile_sizes)/sizeof(tile_sizes[0]);q++) {
            size_t tile=tile_sizes[q];
            double fs[7],bs[7],ts[7];
            blocked_pipeline(a,b,c,t1,t2,blocked,n,tile);
            tiled_pipeline(a,b,c,tiled,n,tile);
            for(unsigned r=0;r<7;r++) {
                unsigned order[3]={0,1,2};
                for(unsigned k=2;k>0;k--) {
                    unsigned j=next_rng(&order_rng)%(k+1u);
                    unsigned tmp=order[k];order[k]=order[j];order[j]=tmp;
                }
                for(unsigned k=0;k<3;k++) {
                    double s=now_s();
                    if(order[k]==0) flat_pipeline(a,b,c,t1,t2,flat,n);
                    else if(order[k]==1) blocked_pipeline(a,b,c,t1,t2,blocked,n,tile);
                    else tiled_pipeline(a,b,c,tiled,n,tile);
                    double elapsed=now_s()-s;
                    if(order[k]==0) fs[r]=elapsed;
                    else if(order[k]==1) bs[r]=elapsed;
                    else ts[r]=elapsed;
                }
            }
            if(checksum(flat,n)!=flat_hash || checksum(blocked,n)!=flat_hash ||
               checksum(tiled,n)!=flat_hash || memcmp(flat,blocked,n)!=0 ||
               memcmp(flat,tiled,n)!=0) {
                fprintf(stderr,"pipeline checksum mismatch size=%zu tile=%zu\n",n,tile);return 3;
            }
            double flat_s=median7(fs),blocked_s=median7(bs),tiled_s=median7(ts);
            printf("{\"type\":\"bench\",\"working_set_bytes\":%zu,\"tile_bytes\":%zu,\"repetitions\":7,\"order\":\"randomized\",\"flat_ms\":%.6f,\"blocked_ms\":%.6f,\"tiled_ms\":%.6f,\"flat_GB_s\":%.3f,\"blocked_GB_s\":%.3f,\"tiled_GB_s\":%.3f,\"blocked_speedup\":%.4f,\"fused_speedup\":%.4f,\"checksum\":\"%016" PRIx64 "\"}\n",
                n,tile,flat_s*1000.0,blocked_s*1000.0,tiled_s*1000.0,
                (double)(n*3u)/flat_s/1e9,(double)(n*3u)/blocked_s/1e9,(double)(n*3u)/tiled_s/1e9,
                flat_s/blocked_s,flat_s/tiled_s,flat_hash);
        }
        free(a);free(b);free(c);free(t1);free(t2);free(flat);free(blocked);free(tiled);
    }
    return 0;
}
