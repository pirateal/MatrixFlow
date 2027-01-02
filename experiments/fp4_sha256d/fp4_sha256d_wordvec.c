#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* MatrixFlow FP4 means a 4-bit LUT2 truth-table descriptor, not IEEE FP4. */
#if defined(MF_USE_AVX512)
typedef uint64_t vector_word __attribute__((vector_size(64)));
typedef union { vector_word v; uint64_t chunk[8]; } bitplane;
#define LANES 512
#define PLANE_CHUNKS 8
#elif defined(MF_USE_AVX2)
typedef uint64_t vector_word __attribute__((vector_size(32)));
typedef union { vector_word v; uint64_t chunk[4]; } bitplane;
#define LANES 256
#define PLANE_CHUNKS 4
#else
typedef uint64_t vector_word;
typedef union { vector_word v; uint64_t chunk[1]; } bitplane;
#define LANES 64
#define PLANE_CHUNKS 1
#endif
typedef struct { bitplane bit[32]; } bs_word;
typedef struct { uint32_t midstate[8]; uint32_t tail[3]; } mining_job;
typedef struct {
    bs_word state[8];
    bs_word schedule[16];
    bs_word initial[8];
} bs_context;

static const uint32_t SHA_IV[8] = {
    0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
    0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
};
static const uint32_t SHA_K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

/* LUT2 input truth-table address is (A << 1) | B. */
static inline bitplane fp4_lut2(bitplane a, bitplane b, uint8_t truth) {
    bitplane out;
    out.v = (vector_word){0};
    if (truth & 0x1u) out.v |= ~a.v & ~b.v;
    if (truth & 0x2u) out.v |= ~a.v &  b.v;
    if (truth & 0x4u) out.v |=  a.v & ~b.v;
    if (truth & 0x8u) out.v |=  a.v &  b.v;
    return out;
}
static inline bitplane bs_xor(bitplane a, bitplane b) { return fp4_lut2(a,b,0x6u); }
static inline bitplane bs_and(bitplane a, bitplane b) { return fp4_lut2(a,b,0x8u); }
static inline bitplane bs_or (bitplane a, bitplane b) { return fp4_lut2(a,b,0xEu); }
static inline bitplane bs_not(bitplane a) { bitplane zero; zero.v=(vector_word){0}; return fp4_lut2(a,zero,0x3u); }
static inline bitplane bs_maj_bit(bitplane a,bitplane b,bitplane c) {
    return bs_or(bs_and(a,b), bs_and(c,bs_or(a,b)));
}
static inline bitplane bs_ch_bit(bitplane x,bitplane y,bitplane z) {
    return bs_xor(z, bs_and(x,bs_xor(y,z)));
}
static void word_zero(bs_word *x) { memset(x,0,sizeof(*x)); }
static void word_constant(bs_word *x, uint32_t value) {
    for (unsigned i=0;i<32;i++) for(unsigned c=0;c<PLANE_CHUNKS;c++) x->bit[i].chunk[c] = ((value >> i) & 1u) ? UINT64_MAX : 0;
}
static void word_from_lanes(bs_word *x, const uint32_t values[LANES]) {
    word_zero(x);
    for (unsigned lane=0;lane<LANES;lane++) {
        uint64_t mask=UINT64_C(1)<<(lane%64u);
        for (unsigned bit=0;bit<32;bit++)
            if ((values[lane]>>bit)&1u) x->bit[bit].chunk[lane/64u] |= mask;
    }
}
static void word_to_lanes(const bs_word *x, uint32_t values[LANES]) {
    for (unsigned lane=0;lane<LANES;lane++) {
        uint32_t v=0;
        for (unsigned bit=0;bit<32;bit++) v |= (uint32_t)((x->bit[bit].chunk[lane/64u]>>(lane%64u))&1u)<<bit;
        values[lane]=v;
    }
}
static void word_rotr(bs_word *out,const bs_word *in,unsigned n) {
    for (unsigned bit=0;bit<32;bit++) out->bit[bit]=in->bit[(bit+n)&31u];
}
static void word_shr(bs_word *out,const bs_word *in,unsigned n) {
    for (unsigned bit=0;bit<32;bit++) { if(bit+n<32u) out->bit[bit]=in->bit[bit+n]; else out->bit[bit].v=(vector_word){0}; }
}
static void word_sigma0(bs_word *out,const bs_word *x) {
    bs_word a,b,c; word_rotr(&a,x,7); word_rotr(&b,x,18); word_shr(&c,x,3);
    for(unsigned i=0;i<32;i++) out->bit[i]=bs_xor(bs_xor(a.bit[i],b.bit[i]),c.bit[i]);
}
static void word_sigma1(bs_word *out,const bs_word *x) {
    bs_word a,b,c; word_rotr(&a,x,17); word_rotr(&b,x,19); word_shr(&c,x,10);
    for(unsigned i=0;i<32;i++) out->bit[i]=bs_xor(bs_xor(a.bit[i],b.bit[i]),c.bit[i]);
}
static void word_big0(bs_word *out,const bs_word *x) {
    bs_word a,b,c; word_rotr(&a,x,2); word_rotr(&b,x,13); word_rotr(&c,x,22);
    for(unsigned i=0;i<32;i++) out->bit[i]=bs_xor(bs_xor(a.bit[i],b.bit[i]),c.bit[i]);
}
static void word_big1(bs_word *out,const bs_word *x) {
    bs_word a,b,c; word_rotr(&a,x,6); word_rotr(&b,x,11); word_rotr(&c,x,25);
    for(unsigned i=0;i<32;i++) out->bit[i]=bs_xor(bs_xor(a.bit[i],b.bit[i]),c.bit[i]);
}
static void word_ch(bs_word *out,const bs_word *x,const bs_word *y,const bs_word *z) {
    for(unsigned i=0;i<32;i++) out->bit[i]=bs_ch_bit(x->bit[i],y->bit[i],z->bit[i]);
}
static void word_maj(bs_word *out,const bs_word *x,const bs_word *y,const bs_word *z) {
    for(unsigned i=0;i<32;i++) out->bit[i]=bs_maj_bit(x->bit[i],y->bit[i],z->bit[i]);
}
static void word_add2(bs_word *out,const bs_word *a,const bs_word *b) {
    bitplane carry; carry.v=(vector_word){0};
    for(unsigned i=0;i<32;i++) {
        bitplane p=bs_xor(a->bit[i],b->bit[i]);
        bitplane g=bs_and(a->bit[i],b->bit[i]);
        out->bit[i]=bs_xor(p,carry);
        carry=bs_or(g,bs_and(p,carry));
    }
}
static void word_shl1(bs_word *out,const bs_word *in) {
    out->bit[0].v=(vector_word){0};
    for(unsigned i=1;i<32;i++) out->bit[i]=in->bit[i-1];
}
static void word_csa(bs_word *sum,bs_word *carry,const bs_word *a,const bs_word *b,const bs_word *c) {
    for(unsigned i=0;i<32;i++) {
        sum->bit[i]=bs_xor(bs_xor(a->bit[i],b->bit[i]),c->bit[i]);
        carry->bit[i]=bs_maj_bit(a->bit[i],b->bit[i],c->bit[i]);
    }
}
/* Carry-save compression reduces four/five operands before one final carry-propagate add. */
static void word_add4(bs_word *out,const bs_word *a,const bs_word *b,const bs_word *c,const bs_word *d) {
    bs_word s1,c1,c1s,s2,c2,c2s;
    word_csa(&s1,&c1,a,b,c); word_shl1(&c1s,&c1);
    word_csa(&s2,&c2,&s1,&c1s,d); word_shl1(&c2s,&c2);
    word_add2(out,&s2,&c2s);
}
static void word_add5(bs_word *out,const bs_word *a,const bs_word *b,const bs_word *c,const bs_word *d,const bs_word *e) {
    bs_word s1,c1,c1s,s2,c2,c2s,s3,c3,c3s;
    word_csa(&s1,&c1,a,b,c); word_shl1(&c1s,&c1);
    word_csa(&s2,&c2,d,e,&s1); word_shl1(&c2s,&c2);
    word_csa(&s3,&c3,&c1s,&c2s,&s2); word_shl1(&c3s,&c3);
    word_add2(out,&s3,&c3s);
}

static uint32_t rotr32(uint32_t x,unsigned n) { return (x>>n)|(x<<(32u-n)); }
static uint32_t be32(const uint8_t *p) {
    return ((uint32_t)p[0]<<24)|((uint32_t)p[1]<<16)|((uint32_t)p[2]<<8)|(uint32_t)p[3];
}
static void put_be32(uint8_t *p,uint32_t x) {
    p[0]=(uint8_t)(x>>24); p[1]=(uint8_t)(x>>16); p[2]=(uint8_t)(x>>8); p[3]=(uint8_t)x;
}
static void sha256_compress_ref(uint32_t state[8],const uint8_t block[64]) {
    uint32_t w[64];
    for(unsigned i=0;i<16;i++) w[i]=be32(block+4u*i);
    for(unsigned i=16;i<64;i++) {
        uint32_t s0=rotr32(w[i-15],7)^rotr32(w[i-15],18)^(w[i-15]>>3);
        uint32_t s1=rotr32(w[i-2],17)^rotr32(w[i-2],19)^(w[i-2]>>10);
        w[i]=w[i-16]+s0+w[i-7]+s1;
    }
    uint32_t a=state[0],b=state[1],c=state[2],d=state[3];
    uint32_t e=state[4],f=state[5],g=state[6],h=state[7];
    for(unsigned i=0;i<64;i++) {
        uint32_t s1=rotr32(e,6)^rotr32(e,11)^rotr32(e,25);
        uint32_t ch=(e&f)^(~e&g);
        uint32_t t1=h+s1+ch+SHA_K[i]+w[i];
        uint32_t s0=rotr32(a,2)^rotr32(a,13)^rotr32(a,22);
        uint32_t maj=(a&b)^(a&c)^(b&c);
        uint32_t t2=s0+maj;
        h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    state[0]+=a;state[1]+=b;state[2]+=c;state[3]+=d;
    state[4]+=e;state[5]+=f;state[6]+=g;state[7]+=h;
}
static void sha256_ref(const uint8_t *data,size_t len,uint8_t out[32]) {
    uint32_t state[8]; memcpy(state,SHA_IV,sizeof(state));
    size_t full=len/64u;
    for(size_t i=0;i<full;i++) sha256_compress_ref(state,data+64u*i);
    uint8_t tail[128]={0}; size_t rem=len%64u;
    if(rem) memcpy(tail,data+64u*full,rem);
    tail[rem]=0x80u;
    size_t padded=(rem<56u)?64u:128u;
    uint64_t bits=(uint64_t)len*8u;
    for(unsigned i=0;i<8;i++) tail[padded-1u-i]=(uint8_t)(bits>>(8u*i));
    sha256_compress_ref(state,tail);
    if(padded==128u) sha256_compress_ref(state,tail+64);
    for(unsigned i=0;i<8;i++) put_be32(out+4u*i,state[i]);
}
static void sha256d_ref_header(const uint8_t header[80],uint32_t nonce,uint8_t out[32]) {
    uint8_t h[80],first[32]; memcpy(h,header,80);
    h[76]=(uint8_t)nonce;h[77]=(uint8_t)(nonce>>8);h[78]=(uint8_t)(nonce>>16);h[79]=(uint8_t)(nonce>>24);
    sha256_ref(h,sizeof(h),first); sha256_ref(first,sizeof(first),out);
}
static void mining_job_prepare(mining_job *job,const uint8_t header[80]) {
    memcpy(job->midstate,SHA_IV,sizeof(job->midstate));
    sha256_compress_ref(job->midstate,header); /* Bitcoin midstate: first 64 header bytes, without padding. */
    for(unsigned i=0;i<3;i++) job->tail[i]=be32(header+64u+4u*i);
}
static void sha256d_job_ref(const mining_job *job,uint32_t nonce,uint8_t out[32]) {
    uint8_t block[64]={0},outer[64]={0};
    uint32_t state[8]; memcpy(state,job->midstate,sizeof(state));
    put_be32(block,job->tail[0]); put_be32(block+4,job->tail[1]); put_be32(block+8,job->tail[2]);
    uint32_t swapped=((nonce&0x000000ffu)<<24)|((nonce&0x0000ff00u)<<8)|
                     ((nonce&0x00ff0000u)>>8)|((nonce&0xff000000u)>>24);
    put_be32(block+12,swapped); put_be32(block+16,0x80000000u); put_be32(block+60,640u);
    sha256_compress_ref(state,block);
    for(unsigned i=0;i<8;i++) put_be32(outer+4u*i,state[i]);
    put_be32(outer+32,0x80000000u); put_be32(outer+60,256u);
    memcpy(state,SHA_IV,sizeof(state)); sha256_compress_ref(state,outer);
    for(unsigned i=0;i<8;i++) put_be32(out+4u*i,state[i]);
}
static void bs_compress(bs_context *ctx) {
    bs_word a=ctx->state[0],b=ctx->state[1],c=ctx->state[2],d=ctx->state[3];
    bs_word e=ctx->state[4],f=ctx->state[5],g=ctx->state[6],h=ctx->state[7];
    for(unsigned t=0;t<64;t++) {
        unsigned slot=t&15u;
        if(t>=16u) {
            bs_word s0,s1,next;
            word_sigma0(&s0,&ctx->schedule[(t-15u)&15u]);
            word_sigma1(&s1,&ctx->schedule[(t-2u)&15u]);
            word_add4(&next,&ctx->schedule[slot],&ctx->schedule[(t-7u)&15u],&s0,&s1);
            ctx->schedule[slot]=next;
        }
        bs_word s1,ch,k,t1,s0,maj,t2,new_e,new_a;
        word_big1(&s1,&e); word_ch(&ch,&e,&f,&g); word_constant(&k,SHA_K[t]);
        word_add5(&t1,&h,&s1,&ch,&k,&ctx->schedule[slot]);
        word_big0(&s0,&a); word_maj(&maj,&a,&b,&c); word_add2(&t2,&s0,&maj);
        word_add2(&new_e,&d,&t1); word_add2(&new_a,&t1,&t2);
        h=g;g=f;f=e;e=new_e;d=c;c=b;b=a;a=new_a;
    }
    bs_word final_word;
    bs_word *working[8]={&a,&b,&c,&d,&e,&f,&g,&h};
    for(unsigned i=0;i<8;i++) { word_add2(&final_word,&ctx->initial[i],working[i]); ctx->state[i]=final_word; }
}
static void bs_context_from_state(bs_context *ctx,const uint32_t state[8]) {
    for(unsigned i=0;i<8;i++) { word_constant(&ctx->state[i],state[i]); ctx->initial[i]=ctx->state[i]; }
}
static void sha256d_fp4_batch(const mining_job *job,uint32_t first_nonce,uint8_t out[LANES][32]) {
    bs_context ctx;
    bs_context_from_state(&ctx,job->midstate);
    word_constant(&ctx.schedule[0],job->tail[0]);
    word_constant(&ctx.schedule[1],job->tail[1]);
    word_constant(&ctx.schedule[2],job->tail[2]);
    uint32_t nonce_words[LANES];
    for(unsigned lane=0;lane<LANES;lane++) {
        uint32_t nonce=first_nonce+(uint32_t)lane;
        nonce_words[lane]=((nonce&0x000000ffu)<<24)|((nonce&0x0000ff00u)<<8)|
                          ((nonce&0x00ff0000u)>>8)|((nonce&0xff000000u)>>24);
    }
    word_from_lanes(&ctx.schedule[3],nonce_words);
    word_constant(&ctx.schedule[4],0x80000000u);
    for(unsigned i=5;i<15;i++) word_zero(&ctx.schedule[i]);
    word_constant(&ctx.schedule[15],640u);
    bs_compress(&ctx);

    /* Outer SHA-256 block: 32-byte inner digest followed by standard padding. */
    memcpy(ctx.schedule,ctx.state,8u*sizeof(bs_word));
    word_constant(&ctx.schedule[8],0x80000000u);
    for(unsigned i=9;i<15;i++) word_zero(&ctx.schedule[i]);
    word_constant(&ctx.schedule[15],256u);
    for(unsigned i=0;i<8;i++) word_constant(&ctx.state[i],SHA_IV[i]);
    memcpy(ctx.initial,ctx.state,sizeof(ctx.state));
    bs_compress(&ctx);

    uint32_t words[8][LANES];
    for(unsigned i=0;i<8;i++) word_to_lanes(&ctx.state[i],words[i]);
    for(unsigned lane=0;lane<LANES;lane++)
        for(unsigned i=0;i<8;i++) put_be32(out[lane]+4u*i,words[i][lane]);
}

static int test_fp4_lut2(void) {
    bitplane a,b; memset(&a,0,sizeof(a)); memset(&b,0,sizeof(b));
    for(unsigned lane=0;lane<LANES;lane++) {
        unsigned av=(lane>>1)&1u, bv=lane&1u;
        uint64_t mask=UINT64_C(1)<<(lane%64u);
        if(av) a.chunk[lane/64u] |= mask;
        if(bv) b.chunk[lane/64u] |= mask;
    }
    for(unsigned truth=0;truth<16;truth++) {
        bitplane out=fp4_lut2(a,b,(uint8_t)truth);
        for(unsigned lane=0;lane<LANES;lane++) {
            unsigned index=(((lane>>1)&1u)<<1)|(lane&1u);
            unsigned want=(truth>>index)&1u;
            unsigned got=(unsigned)((out.chunk[lane/64u]>>(lane%64u))&1u);
            if(got!=want) { fprintf(stderr,"FAIL LUT2 truth=%u lane=%u\n",truth,lane); return 0; }
        }
    }
    return 1;
}
static int test_sha256_abc(void) {
    static const char expected[]="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    uint8_t digest[32]; sha256_ref((const uint8_t *)"abc",3,digest);
    for(unsigned i=0;i<32;i++) {
        char pair[3]; (void)snprintf(pair,sizeof(pair),"%02x",digest[i]);
        if(pair[0]!=expected[2u*i]||pair[1]!=expected[2u*i+1u]) return 0;
    }
    return 1;
}
static int test_arbitrary_header(void) {
    uint8_t header[80],got[LANES][32],ref[32];
    uint32_t x=0x6d2b79f5u;
    for(unsigned i=0;i<80;i++) { x^=x<<13; x^=x>>17; x^=x<<5; header[i]=(uint8_t)x; }
    mining_job job; mining_job_prepare(&job,header);
    const uint32_t start=0x89abcdefu;
    sha256d_fp4_batch(&job,start,got);
    for(unsigned lane=0;lane<LANES;lane++) {
        sha256d_ref_header(header,start+lane,ref);
        if(memcmp(got[lane],ref,32)!=0) { fprintf(stderr,"FAIL arbitrary header lane=%u\n",lane); return 0; }
    }
    return 1;
}

static const uint8_t GENESIS_HEADER[80] = {
    0x01,0x00,0x00,0x00,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0x3b,0xa3,0xed,0xfd,0x7a,0x7b,0x12,0xb2,0x7a,0xc7,0x2c,0x3e,0x67,0x76,0x8f,0x61,
    0x7f,0xc8,0x1b,0xc3,0x88,0x8a,0x51,0x32,0x3a,0x9f,0xb8,0xaa,0x4b,0x1e,0x5e,0x4a,
    0x29,0xab,0x5f,0x49,0xff,0xff,0x00,0x1d,0x1d,0xac,0x2b,0x7c
};
static int self_test(void) {
    if(!test_fp4_lut2()) return 0;
    if(!test_sha256_abc()) { fprintf(stderr,"FAIL SHA-256 abc test vector\n"); return 0; }
    if(!test_arbitrary_header()) return 0;
    static const char *genesis_raw="6fe28c0ab6f1b372c1a6a246ae63f74f931e8365e15a089c68d6190000000000";
    mining_job job; mining_job_prepare(&job,GENESIS_HEADER);
    uint8_t got[LANES][32],ref[32];
    uint32_t start=2083236893u-61u;
    sha256d_fp4_batch(&job,start,got);
    for(unsigned lane=0;lane<LANES;lane++) {
        sha256d_ref_header(GENESIS_HEADER,start+lane,ref);
        if(memcmp(got[lane],ref,32)!=0) {
            fprintf(stderr,"FAIL lane=%u nonce=%" PRIu32 "\n",lane,start+lane);
            return 0;
        }
    }
    for(unsigned i=0;i<32;i++) {
        char pair[3]; (void)snprintf(pair,sizeof(pair),"%02x",got[61][i]);
        if(pair[0]!=genesis_raw[2u*i]||pair[1]!=genesis_raw[2u*i+1u]) {
            fprintf(stderr,"FAIL genesis known digest at byte %u\n",i); return 0;
        }
    }
    printf("PASS: all 16 FP4 LUT2 descriptors\n");
    printf("PASS: SHA-256 abc test vector\n");
    printf("PASS: arbitrary 80-byte header, all %u lanes\n",LANES);
    printf("PASS: %u bit-sliced SHA-256d lanes match independent scalar reference\n",LANES);
    printf("PASS: Bitcoin genesis block header digest verified\n");
    printf("INFO: lanes_per_batch=%u bitplane_word_bytes=%zu context_bytes=%zu output_bytes=%zu\n",
           LANES,sizeof(bs_word),sizeof(bs_context),sizeof(got));
    return 1;
}
static double monotonic_seconds(void) {
    struct timespec ts; if(clock_gettime(CLOCK_MONOTONIC,&ts)!=0) return 0.0;
    return (double)ts.tv_sec+(double)ts.tv_nsec/1e9;
}
static int bench_batches(unsigned long batches) {
    mining_job job; mining_job_prepare(&job,GENESIS_HEADER);
    uint8_t out[LANES][32],scalar_out[32]; uint64_t checksum=UINT64_C(1469598103934665603);
    double start=monotonic_seconds();
    for(unsigned long b=0;b<batches;b++) {
        sha256d_fp4_batch(&job,(uint32_t)(b*LANES),out);
        for(unsigned lane=0;lane<LANES;lane++) for(unsigned j=0;j<32;j++) {
            checksum^=out[lane][j]; checksum*=UINT64_C(1099511628211);
        }
    }
    double fp4_elapsed=monotonic_seconds()-start;
    uint64_t scalar_checksum=UINT64_C(1469598103934665603);
    start=monotonic_seconds();
    for(unsigned long b=0;b<batches;b++) for(unsigned lane=0;lane<LANES;lane++) {
        sha256d_job_ref(&job,(uint32_t)(b*LANES+lane),scalar_out);
        for(unsigned j=0;j<32;j++) { scalar_checksum^=scalar_out[j]; scalar_checksum*=UINT64_C(1099511628211); }
    }
    double scalar_elapsed=monotonic_seconds()-start;
    double hashes=(double)batches*(double)LANES;
    printf("implementation=fp4_bitsliced batches=%lu hashes=%.0f elapsed_seconds=%.6f hashes_per_second=%.3f checksum=%016" PRIx64 "\n",
           batches,hashes,fp4_elapsed,fp4_elapsed>0.0?hashes/fp4_elapsed:0.0,checksum);
    printf("implementation=scalar_reference batches=%lu hashes=%.0f elapsed_seconds=%.6f hashes_per_second=%.3f checksum=%016" PRIx64 "\n",
           batches,hashes,scalar_elapsed,scalar_elapsed>0.0?hashes/scalar_elapsed:0.0,scalar_checksum);
    if(checksum!=scalar_checksum) { fprintf(stderr,"benchmark checksum mismatch\n"); return 1; }
    return 0;
}
int main(int argc,char **argv) {
    if(argc==1||strcmp(argv[1],"--self-test")==0) return self_test()?0:1;
    if(strcmp(argv[1],"--bench-batches")==0 && argc==3) {
        char *end=NULL; unsigned long n=strtoul(argv[2],&end,10);
        if(end==argv[2]||*end!='\0'||n==0) { fprintf(stderr,"usage: %s --bench-batches N\n",argv[0]); return 2; }
        return bench_batches(n);
    }
    fprintf(stderr,"usage: %s [--self-test | --bench-batches N]\n",argv[0]);
    return 2;
}
