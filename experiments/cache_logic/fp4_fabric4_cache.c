// MatrixFlow four-node FP4 fabric: direct, four-table, fused, and packed-fused forms.
// Software benchmark only; the CPU and its caches remain clocked.
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define DOMAIN 65536u
#define OPS 8000000u
#define REPEATS 5u
#define PACKED_BYTES (DOMAIN * 3u / 2u)
static volatile uint32_t sink;

static inline uint16_t node(uint8_t a,uint8_t b,uint8_t c,uint8_t d) {
    uint8_t x=(a*a+3u*a+5u)&15u, y=(b*b+3u*b+5u)&15u;
    uint8_t z=(c*c+3u*c+5u)&15u, w=(d*d+3u*d+5u)&15u;
    uint8_t m=(x^((y<<1)|(y>>3))^((z<<2)|(z>>2))^((w<<3)|(w>>1)))&15u;
    uint8_t p=(x+3u*y+5u*z+7u*w+m)&15u, r=(m^(p>>1))&3u;
    return (uint16_t)(m|(p<<4)|(r<<8)|((((p+x+z)&3u)!=0u)<<10)|((((y^w^m)&8u)!=0u)<<11));
}
static inline uint16_t fabric_direct(uint32_t k) {
    uint8_t a=(k>>12)&15,b=(k>>8)&15,c=(k>>4)&15,d=k&15;
    uint16_t n0=node(a,b,c,d),n1=node(b,c,d,a),n2=node(c,d,a,b),n3=node(d,a,b,c);
    uint8_t grant=((n0>>10)&1u)&((n1>>10)&1u)&((n2>>10)&1u)&((n3>>10)&1u);
    uint8_t drop=((n0>>11)|(n1>>11)|(n2>>11)|(n3>>11))&1u;
    uint8_t route=((n0>>8)^(n1>>8)^(n2>>8)^(n3>>8))&3u;
    uint8_t priority=(((n0>>4)&15u)+((n1>>4)&15u)+((n2>>4)&15u)+((n3>>4)&15u))&15u;
    uint8_t sig=(n0^n1^n2^n3)&15u;
    return (uint16_t)(grant|(drop<<1)|(route<<2)|(priority<<4)|(sig<<8));
}
static inline uint16_t combine(const uint16_t*t0,const uint16_t*t1,const uint16_t*t2,const uint16_t*t3,uint32_t k) {
    uint16_t a=t0[k],b=t1[k],c=t2[k],d=t3[k];
    uint8_t g=((a>>10)&1u)&((b>>10)&1u)&((c>>10)&1u)&((d>>10)&1u);
    uint8_t drop=((a>>11)|(b>>11)|(c>>11)|(d>>11))&1u;
    uint8_t route=((a>>8)^(b>>8)^(c>>8)^(d>>8))&3u;
    uint8_t p=(((a>>4)&15u)+((b>>4)&15u)+((c>>4)&15u)+((d>>4)&15u))&15u;
    uint8_t sig=(a^b^c^d)&15u;
    return (uint16_t)(g|(drop<<1)|(route<<2)|(p<<4)|(sig<<8));
}
static inline void packed_set(uint8_t *p,uint32_t k,uint16_t v) {
    uint32_t pair=k>>1, off=pair*3u;
    if((k&1u)==0u) {
        p[off]=(uint8_t)v;
        p[off+1]=(uint8_t)((p[off+1]&0xf0u)|((v>>8)&0x0fu));
    } else {
        p[off+1]=(uint8_t)((p[off+1]&0x0fu)|((v&0x0fu)<<4));
        p[off+2]=(uint8_t)(v>>4);
    }
}
static inline uint16_t packed_get(const uint8_t *p,uint32_t k) {
    uint32_t pair=k>>1, off=pair*3u;
    if((k&1u)==0u) return (uint16_t)p[off]|((uint16_t)(p[off+1]&0x0fu)<<8);
    return (uint16_t)(p[off+1]>>4)|((uint16_t)p[off+2]<<4);
}
static double now_s(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t);
    return (double)t.tv_sec+(double)t.tv_nsec*1e-9;
}
static uint32_t rng(uint32_t*s) { *s^=*s<<13; *s^=*s>>17; *s^=*s<<5; return *s; }
static uint16_t *build_node(unsigned n) {
    uint16_t*t=malloc(DOMAIN*sizeof(*t)); if(!t)return NULL;
    for(uint32_t k=0;k<DOMAIN;k++) {
        uint8_t a=(k>>12)&15,b=(k>>8)&15,c=(k>>4)&15,d=k&15;
        if(n==0)t[k]=node(a,b,c,d); else if(n==1)t[k]=node(b,c,d,a);
        else if(n==2)t[k]=node(c,d,a,b); else t[k]=node(d,a,b,c);
    }
    return t;
}
static uint16_t *load_fused(const char *path) {
    FILE *fp=fopen(path,"rb");
    if(!fp) { perror("open compiled LUT"); return NULL; }
    unsigned char magic[8], raw[DOMAIN*2u];
    const unsigned char expected[8]={'M','F','L','U','T','1',0,0};
    if(fread(magic,1,8,fp)!=8 || memcmp(magic,expected,8)!=0 ||
       fread(raw,1,sizeof(raw),fp)!=sizeof(raw) || fgetc(fp)!=EOF) {
        fprintf(stderr,"COMPILED_LUT_FORMAT_FAIL\\n");
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    uint16_t *table=malloc(DOMAIN*sizeof(*table));
    if(!table) return NULL;
    for(uint32_t i=0;i<DOMAIN;i++)
        table[i]=(uint16_t)raw[i*2u] | ((uint16_t)raw[i*2u+1u]<<8);
    return table;
}
static uint16_t *build_fused(void) {
    uint16_t*t=malloc(DOMAIN*sizeof(*t)); if(!t)return NULL;
    for(uint32_t k=0;k<DOMAIN;k++) t[k]=fabric_direct(k);
    return t;
}
static uint8_t *build_packed(void) {
    uint8_t*t=calloc(PACKED_BYTES,1u); if(!t)return NULL;
    for(uint32_t k=0;k<DOMAIN;k++) packed_set(t,k,fabric_direct(k));
    return t;
}
static double median5(double v[REPEATS]) {
    for(unsigned i=0;i<REPEATS;i++) for(unsigned j=i+1;j<REPEATS;j++)
        if(v[j]<v[i]) { double t=v[i]; v[i]=v[j]; v[j]=t; }
    return v[REPEATS/2];
}
static void bench(const char*name,unsigned mode,uint16_t *const t[4],const uint16_t*fused,const uint8_t*packed) {
    double times[REPEATS];
    for(unsigned rep=0;rep<REPEATS;rep++) {
        uint32_t state=0x4d463034u,acc=0;
        double start=now_s();
        for(uint32_t i=0;i<OPS;i++) {
            uint32_t k=rng(&state)&(DOMAIN-1u);
            uint16_t v=mode==0?fabric_direct(k):
                (mode==1?combine(t[0],t[1],t[2],t[3],k):
                (mode==2?fused[k]:packed_get(packed,k)));
            acc=(acc<<1|acc>>31)^v;
        }
        times[rep]=now_s()-start; sink^=acc;
    }
    double elapsed=median5(times);
    uint32_t bytes=mode==0?0u:(mode==1?DOMAIN*8u:(mode==2?DOMAIN*2u:PACKED_BYTES));
    printf("FABRIC_CASE mode=%s working_set_bytes=%u ops=%u median_seconds=%.6f ops_per_second=%.0f ns_per_op=%.2f\n",
        name,bytes,OPS,elapsed,OPS/elapsed,elapsed*1e9/OPS);
}
int main(int argc,char **argv) {
    uint16_t*t[4]; for(unsigned n=0;n<4;n++) if(!(t[n]=build_node(n))) return 2;
    uint16_t*fused=argc>1?load_fused(argv[1]):build_fused(); if(!fused)return 2;
    uint8_t*packed=build_packed(); if(!packed)return 2;
    for(uint32_t k=0;k<DOMAIN;k++) {
        uint16_t expected=fabric_direct(k);
        if(expected!=combine(t[0],t[1],t[2],t[3],k)||expected!=fused[k]||expected!=packed_get(packed,k)) {
            fprintf(stderr,"FABRIC_VERIFY_FAIL %u\n",k); return 3;
        }
    }
    printf("MATRIXFLOW_CACHE_FABRIC4_VERIFY_PASS domain=%u nodes=4 four_table_bytes=%u fused_table_bytes=%u packed_table_bytes=%u\n",
        DOMAIN,DOMAIN*8u,DOMAIN*2u,PACKED_BYTES);
    bench("four_direct",0,t,fused,packed);
    bench("four_node_lut",1,t,fused,packed);
    bench("fused_lut",2,t,fused,packed);
    bench("packed_fused_lut",3,t,fused,packed);
    printf("SINK=%u\n",sink);
    for(unsigned n=0;n<4;n++) { free(t[n]); }
    free(fused);
    free(packed);
    return 0;
}
