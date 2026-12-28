// MatrixFlow cache-resident FP4 logic microbenchmark.
// Software model only: CPU instructions and cache accesses remain clocked.
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define DOMAIN 65536u
#define OPS 12000000u
#define REPEATS 5u
static volatile uint32_t sink;

static inline uint16_t fp4_logic(uint8_t a,uint8_t b,uint8_t c,uint8_t d) {
    uint8_t x=(uint8_t)((a*a+3u*a+5u)&15u);
    uint8_t y=(uint8_t)((b*b+3u*b+5u)&15u);
    uint8_t z=(uint8_t)((c*c+3u*c+5u)&15u);
    uint8_t w=(uint8_t)((d*d+3u*d+5u)&15u);
    uint8_t mix=(uint8_t)((x^((y<<1)|(y>>3))^((z<<2)|(z>>2))^((w<<3)|(w>>1)))&15u);
    uint8_t priority=(uint8_t)((x+3u*y+5u*z+7u*w+mix)&15u);
    uint8_t route=(uint8_t)((mix^(priority>>1))&3u);
    uint8_t grant=(uint8_t)(((priority+x+z)&3u)!=0u);
    uint8_t drop=(uint8_t)(((y^w^mix)&8u)!=0u);
    return (uint16_t)(mix|(priority<<4)|(route<<8)|(grant<<10)|(drop<<11));
}
static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return (double)t.tv_sec+(double)t.tv_nsec*1e-9;
}
static uint32_t next_u32(uint32_t *s) {
    *s^=*s<<13; *s^=*s>>17; *s^=*s<<5; return *s;
}
static uint16_t *build_table(void) {
    uint16_t *t=(uint16_t*)malloc(DOMAIN*sizeof(uint16_t));
    if(!t) return NULL;
    for(uint32_t i=0;i<DOMAIN;i++)
        t[i]=fp4_logic((i>>12)&15,(i>>8)&15,(i>>4)&15,i&15);
    return t;
}
static int verify(const uint16_t *t) {
    for(uint32_t i=0;i<DOMAIN;i++) {
        uint16_t v=fp4_logic((i>>12)&15,(i>>8)&15,(i>>4)&15,i&15);
        if(v!=t[i]) { fprintf(stderr,"VERIFY_FAIL index=%u\\n",i); return 0; }
    }
    return 1;
}
static double median5(double v[REPEATS]) {
    for(unsigned i=0;i<REPEATS;i++) for(unsigned j=i+1;j<REPEATS;j++)
        if(v[j]<v[i]) { double t=v[i]; v[i]=v[j]; v[j]=t; }
    return v[REPEATS/2];
}
static void run_case(const char *name,const uint16_t *table,uint32_t mask,int lookup) {
    double times[REPEATS];
    for(unsigned r=0;r<REPEATS;r++) {
        // Identical deterministic key stream for direct and lookup modes.
        uint32_t state=0x4d465032u,acc=0;
        double start=now_s();
        for(uint32_t i=0;i<OPS;i++) {
            uint32_t key=next_u32(&state)&mask;
            uint16_t v=lookup ? table[key] :
                fp4_logic((key>>12)&15,(key>>8)&15,(key>>4)&15,key&15);
            acc=(acc<<1|acc>>31)^v;
        }
        times[r]=now_s()-start;
        sink^=acc;
    }
    double elapsed=median5(times);
    printf("CASE name=%s working_set_bytes=%u mode=%s ops=%u median_seconds=%.6f ops_per_second=%.0f ns_per_op=%.2f\\n",
        name,(mask+1u)*(uint32_t)sizeof(uint16_t),lookup?"lookup":"direct",
        OPS,elapsed,OPS/elapsed,elapsed*1e9/OPS);
}
int main(void) {
    uint16_t *table=build_table();
    if(!table) return 2;
    if(!verify(table)) return 3;
    printf("MATRIXFLOW_CACHE_FP4_VERIFY_PASS domain=%u table_bytes=%u\\n",
        DOMAIN,DOMAIN*(unsigned)sizeof(uint16_t));
    const uint32_t sizes[]={2048,8192,16384,32768,65536};
    for(unsigned i=0;i<sizeof(sizes)/sizeof(sizes[0]);i++) {
        uint32_t n=sizes[i],mask=n-1;
        char label[32];
        snprintf(label,sizeof(label),"%u_entries",n);
        run_case(label,table,mask,0);
        run_case(label,table,mask,1);
    }
    printf("SINK=%u\\n",sink);
    free(table);
    return 0;
}
