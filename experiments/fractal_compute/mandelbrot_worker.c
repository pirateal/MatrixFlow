#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>
static double now_seconds(void) {
 struct timespec ts;
 if (clock_gettime(CLOCK_MONOTONIC,&ts)!=0) { perror("clock_gettime"); exit(2); }
 return (double)ts.tv_sec+(double)ts.tv_nsec/1.0e9;
}
static uint16_t mandelbrot(double cx,double cy,int max_iter) {
 double zx=0.0,zy=0.0; int iter=0;
 while(zx*zx+zy*zy<=4.0 && iter<max_iter) {
  const double nx=zx*zx-zy*zy+cx; zy=2.0*zx*zy+cy; zx=nx; ++iter;
 }
 return (uint16_t)iter;
}
int main(int argc,char **argv) {
 if(argc!=8) { fprintf(stderr,"usage: %s WIDTH HEIGHT MAX_ITER WORKER_ID WORKER_COUNT OUTPUT.raw METRICS.json\n",argv[0]); return 2; }
 const int w=atoi(argv[1]),h=atoi(argv[2]),max_iter=atoi(argv[3]),wid=atoi(argv[4]),workers=atoi(argv[5]);
 const char *out=argv[6],*meta=argv[7];
 if(w<2||h<2||max_iter<1||max_iter>65535||workers<1||wid<0||wid>=workers) { fprintf(stderr,"invalid arguments\n"); return 2; }
 const uint16_t probe=1;
 if(*(const unsigned char *)&probe!=1) { fprintf(stderr,"little-endian CPU required\n"); return 2; }
 const int tile=64,tiles_x=(w+tile-1)/tile,tiles_y=(h+tile-1)/tile,total_tiles=tiles_x*tiles_y;
 const size_t count=(size_t)w*(size_t)h;
 uint16_t *pixels=calloc(count,sizeof(uint16_t));
 if(!pixels) { perror("calloc"); return 2; }
 long long nt=0,np=0;
 const double start=now_seconds();
 #pragma omp parallel for schedule(dynamic,1) reduction(+:nt,np)
 for(int id=0;id<total_tiles;++id) {
  if(id%workers!=wid) continue;
  const int tx=id%tiles_x,ty=id/tiles_x,x0=tx*tile,y0=ty*tile;
  const int x1=(x0+tile<w)?x0+tile:w,y1=(y0+tile<h)?y0+tile:h;
  ++nt; np+=(long long)(x1-x0)*(long long)(y1-y0);
  for(int y=y0;y<y1;++y) {
   const double cy=-1.2+(double)y*(2.4/(double)(h-1));
   for(int x=x0;x<x1;++x) {
    const double cx=-2.2+(double)x*(3.0/(double)(w-1));
    pixels[(size_t)y*w+x]=mandelbrot(cx,cy,max_iter);
   }
  }
 }
 const double elapsed=now_seconds()-start;
 FILE *f=fopen(out,"wb");
 if(!f) { perror(out); free(pixels); return 2; }
 const size_t n=fwrite(pixels,sizeof(uint16_t),count,f); const int cr=fclose(f);
 if(n!=count||cr!=0) { fprintf(stderr,"incomplete raw output\n"); free(pixels); return 2; }
 f=fopen(meta,"w");
 if(!f) { perror(meta); free(pixels); return 2; }
 fprintf(f,"{\n \"worker_id\":%d,\n \"worker_count\":%d,\n \"width\":%d,\n \"height\":%d,\n \"max_iter\":%d,\n \"tile_size\":%d,\n \"tiles\":%lld,\n \"pixels\":%lld,\n \"threads\":%d,\n \"compute_seconds\":%.9f\n}\n",wid,workers,w,h,max_iter,tile,nt,np,omp_get_max_threads(),elapsed);
 fclose(f); free(pixels);
 printf("worker=%d/%d tiles=%lld pixels=%lld threads=%d seconds=%.6f\n",wid,workers,nt,np,omp_get_max_threads(),elapsed);
 return 0;
}
