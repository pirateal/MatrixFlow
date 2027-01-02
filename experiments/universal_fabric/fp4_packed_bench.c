#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <inttypes.h>
#include <stdbool.h>

static volatile uint64_t sink;
static uint64_t now_ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return(uint64_t)t.tv_sec*1000000000ull+(uint64_t)t.tv_nsec;}
static uint64_t hash64(uint64_t x){x^=x>>30;x*=0xbf58476d1ce4e5b9ull;x^=x>>27;x*=0x94d049bb133111ebull;x^=x>>31;return x;}
static inline uint8_t lut2(uint8_t a,uint8_t b,uint8_t t){return(uint8_t)((t>>((a<<1)|b))&1u);}
static inline uint8_t get_fp4(const uint8_t*p,size_t i){uint8_t v=p[i>>1];return(uint8_t)((i&1)?v>>4:v&15);}

/* Same north/west-dependent 2-D LUT lattice, with byte or packed FP4 LUTs. */
static uint64_t run_byte(const uint8_t*top,const uint8_t*left,const uint8_t*d,uint8_t*out,size_t side){
    uint64_t sum=0;
    for(size_t r=0;r<side;r++)for(size_t c=0;c<side;c++){
        size_t i=r*side+c;uint8_t a=r?out[i-side]:top[c],b=c?out[i-1]:left[r];
        out[i]=lut2(a,b,d[i]);sum+=out[i];
    }
    return sum;
}
static uint64_t run_packed(const uint8_t*top,const uint8_t*left,const uint8_t*d,uint8_t*out,size_t side){
    uint64_t sum=0;
    for(size_t r=0;r<side;r++)for(size_t c=0;c<side;c++){
        size_t i=r*side+c;uint8_t a=r?out[i-side]:top[c],b=c?out[i-1]:left[r];
        out[i]=lut2(a,b,get_fp4(d,i));sum+=out[i];
    }
    return sum;
}
static double median(double*v){for(int i=0;i<7;i++)for(int j=i+1;j<7;j++)if(v[j]<v[i]){double t=v[i];v[i]=v[j];v[j]=t;}return v[3];}
static int bench(size_t side){
    size_t n=side*side;uint8_t*top=malloc(side),*left=malloc(side),*db=malloc(n),*dp=calloc((n+1)/2,1),*a=malloc(n),*b=malloc(n);
    if(!top||!left||!db||!dp||!a||!b)return 1;
    for(size_t i=0;i<side;i++){top[i]=(uint8_t)(hash64(i+3)&1);left[i]=(uint8_t)(hash64(i+9)&1);}
    for(size_t i=0;i<n;i++){db[i]=(uint8_t)(hash64(i+21)&15);if(i&1)dp[i>>1]|=(uint8_t)(db[i]<<4);else dp[i>>1]|=db[i];}
    double tb[7],tp[7];unsigned reps=n>=262144?3:10;
    uint64_t expected=run_byte(top,left,db,a,side),packed=run_packed(top,left,dp,b,side);
    if(expected!=packed||memcmp(a,b,n)){fprintf(stderr,"initial mismatch side=%zu\n",side);return 2;}
    for(int s=0;s<7;s++){
        uint64_t t,e,v;
        if(s&1){
            t=now_ns();for(unsigned q=0;q<reps;q++)v=run_byte(top,left,db,a,side);e=now_ns();tb[s]=(double)(e-t)/reps;
            t=now_ns();for(unsigned q=0;q<reps;q++)v=run_packed(top,left,dp,b,side);e=now_ns();tp[s]=(double)(e-t)/reps;
        }else{
            t=now_ns();for(unsigned q=0;q<reps;q++)v=run_packed(top,left,dp,b,side);e=now_ns();tp[s]=(double)(e-t)/reps;
            t=now_ns();for(unsigned q=0;q<reps;q++)v=run_byte(top,left,db,a,side);e=now_ns();tb[s]=(double)(e-t)/reps;
        }
        if(v!=expected||memcmp(a,b,n)){fprintf(stderr,"mismatch side=%zu\n",side);return 3;}
    }
    double byte_ns=median(tb),packed_ns=median(tp);
    printf("%zu,%zu,%zu,%zu,%.1f,%.1f,%.3f,%"PRIu64"\n",side,n,n,(n+1)/2,byte_ns,packed_ns,byte_ns/packed_ns,expected);
    sink+=expected;free(top);free(left);free(db);free(dp);free(a);free(b);return 0;
}
int main(int argc,char**argv){
    bool quick=argc>1&&strcmp(argv[1],"--quick")==0;
    const size_t sides[]={32,64,128,256,512,1024,2048,4096};
    puts("side,nodes,byte_descriptor_bytes,packed_fp4_descriptor_bytes,byte_ns,packed_ns,byte_over_packed,checksum");
    size_t count=quick?5:8;for(size_t i=0;i<count;i++)if(bench(sides[i]))return 1;
    printf("sink=%"PRIu64"\n",sink);return 0;
}
