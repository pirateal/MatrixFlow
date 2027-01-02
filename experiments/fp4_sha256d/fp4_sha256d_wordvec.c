#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef MF_VECTOR_BYTES
#define MF_VECTOR_BYTES 16
#endif
#if MF_VECTOR_BYTES != 16 && MF_VECTOR_BYTES != 32 && MF_VECTOR_BYTES != 64
#error "MF_VECTOR_BYTES must be 16, 32, or 64"
#endif
#if defined(__GNUC__) || defined(__clang__)
typedef uint32_t v32 __attribute__((vector_size(MF_VECTOR_BYTES)));
#else
#error "This prototype currently requires GCC or Clang vector extensions"
#endif
#define LANES ((unsigned)(MF_VECTOR_BYTES / sizeof(uint32_t)))

typedef struct { uint32_t midstate[8], tail[3]; } mining_job;
static const uint32_t IV[8]={0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
static const uint32_t K[64]={
0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u};

static inline v32 lut2(v32 a,v32 b,uint8_t truth) {
    v32 r={0};
    if(truth&1u) r|=~a&~b;
    if(truth&2u) r|=~a&b;
    if(truth&4u) r|=a&~b;
    if(truth&8u) r|=a&b;
    return r;
}
static inline v32 splat(uint32_t x){v32 r; for(unsigned i=0;i<LANES;i++) r[i]=x; return r;}
static inline v32 vxor(v32 a,v32 b){return lut2(a,b,0x6u);}
static inline v32 vand(v32 a,v32 b){return lut2(a,b,0x8u);}
static inline v32 vor(v32 a,v32 b){return lut2(a,b,0xEu);}
static inline v32 rotr(v32 x,unsigned n){return (x>>n)|(x<<(32u-n));}
static inline v32 sigma0(v32 x){return rotr(x,7)^rotr(x,18)^(x>>3);}
static inline v32 sigma1(v32 x){return rotr(x,17)^rotr(x,19)^(x>>10);}
static inline v32 big0(v32 x){return rotr(x,2)^rotr(x,13)^rotr(x,22);}
static inline v32 big1(v32 x){return rotr(x,6)^rotr(x,11)^rotr(x,25);}
static inline v32 ch(v32 x,v32 y,v32 z){return vxor(z,vand(x,vxor(y,z)));}
static inline v32 maj(v32 x,v32 y,v32 z){return vor(vand(x,y),vand(z,vor(x,y)));}
static inline v32 add4(v32 a,v32 b,v32 c,v32 d){return (a+b)+(c+d);}
static inline v32 add5(v32 a,v32 b,v32 c,v32 d,v32 e){return ((a+b)+(c+d))+e;}

static void compress(v32 state[8],v32 w[16]) {
    v32 a=state[0],b=state[1],c=state[2],d=state[3],e=state[4],f=state[5],g=state[6],h=state[7];
#if MF_VECTOR_BYTES == 64
    #pragma GCC unroll 64
#else
    #pragma GCC unroll 4
#endif
    for(unsigned t=0;t<64;t++) {
        unsigned q=t&15u;
        if(t>=16u) w[q]=add4(w[q],sigma0(w[(t-15u)&15u]),w[(t-7u)&15u],sigma1(w[(t-2u)&15u]));
        v32 t1=add5(h,big1(e),ch(e,f,g),splat(K[t]),w[q]);
        v32 t2=big0(a)+maj(a,b,c);
        h=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;
    }
    state[0]+=a;state[1]+=b;state[2]+=c;state[3]+=d;
    state[4]+=e;state[5]+=f;state[6]+=g;state[7]+=h;
}

static uint32_t be32(const uint8_t*p){return((uint32_t)p[0]<<24)|((uint32_t)p[1]<<16)|((uint32_t)p[2]<<8)|p[3];}
static void put_be32(uint8_t*p,uint32_t x){p[0]=(uint8_t)(x>>24);p[1]=(uint8_t)(x>>16);p[2]=(uint8_t)(x>>8);p[3]=(uint8_t)x;}
static uint32_t rotr32(uint32_t x,unsigned n){return(x>>n)|(x<<(32u-n));}
static void compress_ref(uint32_t s[8],const uint8_t block[64]){
    uint32_t w[64];for(unsigned i=0;i<16;i++)w[i]=be32(block+4u*i);
    for(unsigned i=16;i<64;i++){uint32_t x=w[i-15],y=w[i-2];uint32_t s0=rotr32(x,7)^rotr32(x,18)^(x>>3),s1=rotr32(y,17)^rotr32(y,19)^(y>>10);w[i]=w[i-16]+s0+w[i-7]+s1;}
    uint32_t a=s[0],b=s[1],c=s[2],d=s[3],e=s[4],f=s[5],g=s[6],h=s[7];
    for(unsigned i=0;i<64;i++){uint32_t s1=rotr32(e,6)^rotr32(e,11)^rotr32(e,25),cc=(e&f)^(~e&g),t1=h+s1+cc+K[i]+w[i],s0=rotr32(a,2)^rotr32(a,13)^rotr32(a,22),mm=(a&b)^(a&c)^(b&c),t2=s0+mm;h=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;}
    s[0]+=a;s[1]+=b;s[2]+=c;s[3]+=d;s[4]+=e;s[5]+=f;s[6]+=g;s[7]+=h;
}
static void sha256_ref(const uint8_t*data,size_t n,uint8_t out[32]){
    uint32_t s[8];memcpy(s,IV,sizeof(s));size_t full=n/64u;for(size_t i=0;i<full;i++)compress_ref(s,data+64u*i);
    uint8_t tail[128]={0};size_t rem=n%64u;if(rem)memcpy(tail,data+64u*full,rem);tail[rem]=0x80u;size_t padded=rem<56u?64u:128u;uint64_t bits=(uint64_t)n*8u;for(unsigned i=0;i<8;i++)tail[padded-1u-i]=(uint8_t)(bits>>(8u*i));compress_ref(s,tail);if(padded==128u)compress_ref(s,tail+64);for(unsigned i=0;i<8;i++)put_be32(out+4u*i,s[i]);
}
static void sha256d_ref(const uint8_t header[80],uint32_t nonce,uint8_t out[32]){uint8_t h[80],d[32];memcpy(h,header,80);h[76]=(uint8_t)nonce;h[77]=(uint8_t)(nonce>>8);h[78]=(uint8_t)(nonce>>16);h[79]=(uint8_t)(nonce>>24);sha256_ref(h,80,d);sha256_ref(d,32,out);}
static void prepare(mining_job*j,const uint8_t header[80]){memcpy(j->midstate,IV,sizeof(IV));compress_ref(j->midstate,header);for(unsigned i=0;i<3;i++)j->tail[i]=be32(header+64u+4u*i);}
static void sha256d_vec_batch(const mining_job*j,uint32_t base,uint8_t out[LANES][32]){
    v32 st[8],w[16];for(unsigned i=0;i<8;i++)st[i]=splat(j->midstate[i]);
    w[0]=splat(j->tail[0]);w[1]=splat(j->tail[1]);w[2]=splat(j->tail[2]);
    uint32_t nonce[LANES];for(unsigned i=0;i<LANES;i++){uint32_t n=base+i;nonce[i]=((n&0xffu)<<24)|((n&0xff00u)<<8)|((n&0xff0000u)>>8)|((n>>24)&0xffu);}memcpy(&w[3],nonce,sizeof(nonce));
    w[4]=splat(0x80000000u);for(unsigned i=5;i<15;i++)w[i]=splat(0);w[15]=splat(640u);compress(st,w);
    for(unsigned i=0;i<8;i++) w[i]=st[i];
    w[8]=splat(0x80000000u);
    for(unsigned i=9;i<15;i++) w[i]=splat(0);
    w[15]=splat(256u);
    for(unsigned i=0;i<8;i++) st[i]=splat(IV[i]);
    compress(st,w);
    uint32_t words[8][LANES];for(unsigned i=0;i<8;i++)memcpy(words[i],&st[i],sizeof(v32));
    for(unsigned lane=0;lane<LANES;lane++)for(unsigned i=0;i<8;i++)put_be32(out[lane]+4u*i,words[i][lane]);
}
static const uint8_t GENESIS[80]={
0x01,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,,0
0x3b,0xa3,0xed,0xfd,0x7a,0x7b,0x12,0xb2,0x7a,0xc7,0x2c,0x3e,0x67,0x76,0x8f,0x61,0x7f,0xc8,0x1b,0xc3,0x88,0x8a,0x51,0x32,0x3a,0x9f,0xb8,0xaa,0x4b,0x1e,0x5e,0x4a,
0x29,0xab,0x5f,0x49,0xff,0xff,0x00,0x1d,0x1d,0xac,0x2b,0x7c};
static int self_test(void){
    mining_job j;prepare(&j,GENESIS);uint8_t got[LANES][32],ref[32];uint32_t base=2083236893u-(LANES/2u);sha256d_vec_batch(&j,base,got);
    for(unsigned i=0;i<LANES;i++){sha256d_ref(GENESIS,base+i,ref);if(memcmp(got[i],ref,32)){fprintf(stderr,"FAIL lane %u\n",i);return 1;}}
    static const char expected[]="6fe28c0ab6f1b372c1a6a246ae63f74f931e8365e15a089c68d6190000000000";
    for(unsigned i=0;i<32;i++){char b[3];snprintf(b,sizeof(b),"%02x",got[LANES/2u][i]);if(b[0]!=expected[2u*i]||b[1]!=expected[2u*i+1u]){fprintf(stderr,"FAIL genesis digest byte %u\n",i);return 1;}}
    printf("PASS: word-batched FP4 LUT2 SHA-256d, %u lanes\n",(unsigned)LANES);printf("PASS: each lane matches scalar; genesis block digest verified\n");return 0;
}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return(double)t.tv_sec+(double)t.tv_nsec/1e9;}
static int bench(unsigned long batches){
    mining_job j;prepare(&j,GENESIS);uint8_t got[LANES][32],ref[32];uint64_t h1=1469598103934665603ull,h2=1469598103934665603ull;
    double s=now();for(unsigned long b=0;b<batches;b++){sha256d_vec_batch(&j,(uint32_t)(b*LANES),got);for(unsigned i=0;i<LANES;i++)for(unsigned k=0;k<32;k++){h1^=got[i][k];h1*=1099511628211ull;}}double dt=now()-s;
    s=now();for(unsigned long b=0;b<batches;b++)for(unsigned i=0;i<LANES;i++){sha256d_ref(GENESIS,(uint32_t)(b*LANES+i),ref);for(unsigned k=0;k<32;k++){h2^=ref[k];h2*=1099511628211ull;}}double dr=now()-s;
    double n=(double)batches*LANES;printf("backend=fp4_wordbatched lanes=%u batches=%lu hashes=%.0f seconds=%.6f hashes_per_second=%.3f checksum=%016" PRIx64 "\n",(unsigned)LANES,batches,n,dt,n/dt,h1);
    printf("backend=scalar_reference batches=%lu hashes=%.0f seconds=%.6f hashes_per_second=%.3f checksum=%016" PRIx64 "\n",batches,n,dr,dr>0.0?n/dr:0.0,h2);if(h1!=h2){fprintf(stderr,"checksum mismatch\n");return 1;}return 0;
}
int main(int argc,char**argv){if(argc==1||!strcmp(argv[1],"--self-test"))return self_test();if(!strcmp(argv[1],"--bench-batches")&&argc==3){char*e=0;unsigned long n=strtoul(argv[2],&e,10);if(!e||*e||!n)return 2;return bench(n);}fprintf(stderr,"usage: %s [--self-test | --bench-batches N]\n",argv[0]);return 2;}
