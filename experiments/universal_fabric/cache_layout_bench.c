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

/* A 2-D acyclic circuit lattice. Each LUT node consumes the computed outputs
   immediately north and west. Top/left boundary wires are primary inputs. */
static uint64_t row_major(const uint8_t*top,const uint8_t*left,const uint8_t*desc,uint8_t*out,size_t side){
    uint64_t sum=0;
    for(size_t r=0;r<side;r++)for(size_t c=0;c<side;c++){
        size_t i=r*side+c;
        uint8_t a=r?out[i-side]:top[c],b=c?out[i-1]:left[r];
        out[i]=lut2(a,b,desc[i]);sum+=out[i];
    }
    return sum;
}

/* Tile blocks execute on anti-diagonals. A block depends only on its north
   and west predecessor blocks, so this is a valid topological schedule. */
static uint64_t wavefront(const uint8_t*top,const uint8_t*left,const uint8_t*desc,uint8_t*out,size_t side,size_t tile){
    uint64_t sum=0;size_t blocks=(side+tile-1)/tile;
    for(size_t diag=0;diag<2*blocks-1;diag++){
        size_t first=diag>=blocks?diag-(blocks-1):0,last=diag<blocks?diag:blocks-1;
        for(size_t br=first;br<=last;br++){
            size_t bc=diag-br,rb=br*tile,cb=bc*tile;
            size_t re=rb+tile<side?rb+tile:side,ce=cb+tile<side?cb+tile:side;
            for(size_t r=rb;r<re;r++)for(size_t c=cb;c<ce;c++){
                size_t i=r*side+c;
                uint8_t a=r?out[i-side]:top[c],b=c?out[i-1]:left[r];
                out[i]=lut2(a,b,desc[i]);sum+=out[i];
            }
        }
    }
    return sum;
}
static double median(double*v,size_t n){
    for(size_t i=0;i<n;i++)for(size_t j=i+1;j<n;j++)if(v[j]<v[i]){double x=v[i];v[i]=v[j];v[j]=x;}
    return v[n/2];
}
static int bench(size_t side){
    size_t n=side*side;
    uint8_t*top=malloc(side),*left=malloc(side),*desc=malloc(n),*a=malloc(n),*b=malloc(n);
    if(!top||!left||!desc||!a||!b)return 1;
    for(size_t i=0;i<side;i++){top[i]=(uint8_t)(hash64(i+3)&1);left[i]=(uint8_t)(hash64(i+9)&1);}
    for(size_t i=0;i<n;i++)desc[i]=(uint8_t)(hash64(i+21)&15);
    const size_t tiles[]={8,16,32,64};double base[4][7],times[4][7];
    uint64_t expected=row_major(top,left,desc,a,side);
    (void)wavefront(top,left,desc,b,side,8);
    if(memcmp(a,b,n)){fprintf(stderr,"initial correctness failure side=%zu\n",side);return 2;}
    for(size_t s=0;s<7;s++)for(size_t k=0;k<4;k++){
        uint64_t t,e,v;
        if(((s+k)&1)==0){
            t=now_ns();v=row_major(top,left,desc,a,side);e=now_ns();base[k][s]=(double)(e-t);
            t=now_ns();v=wavefront(top,left,desc,b,side,tiles[k]);e=now_ns();times[k][s]=(double)(e-t);
        }else{
            t=now_ns();v=wavefront(top,left,desc,b,side,tiles[k]);e=now_ns();times[k][s]=(double)(e-t);
            t=now_ns();v=row_major(top,left,desc,a,side);e=now_ns();base[k][s]=(double)(e-t);
        }
        if(v!=expected||memcmp(a,b,n)){fprintf(stderr,"correctness mismatch side=%zu tile=%zu\n",side,tiles[k]);return 4;}
    }
    printf("%zu,%zu",side,n);
    for(size_t k=0;k<4;k++){
        double bm=median(base[k],7),tm=median(times[k],7);
        printf(",%.1f,%.1f,%.3f",bm,tm,bm/tm);
    }
    printf(",%"PRIu64"\n",expected);sink+=expected;
    free(top);free(left);free(desc);free(a);free(b);return 0;
}
int main(int argc,char**argv){
    bool quick=argc>1&&strcmp(argv[1],"--quick")==0;
    const size_t sizes[]={32,64,128,256,512,1024,2048,4096};
    puts("side,nodes,base8_ns,tile8_ns,base_over_tile8,base16_ns,tile16_ns,base_over_tile16,base32_ns,tile32_ns,base_over_tile32,base64_ns,tile64_ns,base_over_tile64,checksum");
    size_t count=quick?5:8;
    for(size_t i=0;i<count;i++)if(bench(sizes[i]))return 1;
    printf("sink=%"PRIu64"\n",sink);return 0;
}
