#define _POSIX_C_SOURCE 200809L
#define main matrixflow_adapter_correctness_main
#include "matrixflow_tcg_fp4_adapter.c"
#undef main
#include <time.h>
#if defined(__x86_64__) || defined(_M_X64)
typedef uint64_t mf_vec __attribute__((vector_size(32)));
#define MF_VLANES 4
#define MF_VECTOR "AVX2-width 4x64-bit (compiler vector extensions)"
#elif defined(__aarch64__)
typedef uint64_t mf_vec __attribute__((vector_size(16)));
#define MF_VLANES 2
#define MF_VECTOR "NEON-width 2x64-bit (compiler vector extensions)"
#else
typedef uint64_t mf_vec __attribute__((vector_size(8)));
#define MF_VLANES 1
#define MF_VECTOR "scalar fallback"
#endif
static volatile uint64_t sink;
static double now_s(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return(double)t.tv_sec+(double)t.tv_nsec*1e-9;}
static uint64_t mix(uint64_t h,uint64_t x){h^=x+UINT64_C(0x9e3779b97f4a7c15)+(h<<6)+(h>>2);return h;}
static inline mf_vec vxor(mf_vec a,mf_vec b){return a^b;}
static inline mf_vec vand(mf_vec a,mf_vec b){return a&b;}
static inline mf_vec vor(mf_vec a,mf_vec b){return a|b;}
static inline mf_vec vnot(mf_vec a){return ~a;}
static inline mf_vec vadd(mf_vec a[64],mf_vec b[64],mf_vec o[64]){
 mf_vec c={0};for(unsigned i=0;i<64;i++){mf_vec p=vxor(a[i],b[i]),g=vand(a[i],b[i]);o[i]=vxor(p,c);c=vor(g,vand(p,c));}return c;
}
static inline void vsub(mf_vec a[64],mf_vec b[64],mf_vec o[64]){
 mf_vec c;for(unsigned j=0;j<MF_VLANES;j++)((uint64_t*)&c)[j]=UINT64_MAX;
 for(unsigned i=0;i<64;i++){mf_vec nb=vnot(b[i]),p=vxor(a[i],nb),g=vand(a[i],nb);o[i]=vxor(p,c);c=vor(g,vand(p,c));}
}
static inline mf_vec vult(mf_vec a[64],mf_vec b[64]){
 mf_vec c;for(unsigned j=0;j<MF_VLANES;j++)((uint64_t*)&c)[j]=UINT64_MAX;
 for(unsigned i=0;i<64;i++){mf_vec nb=vnot(b[i]),p=vxor(a[i],nb),g=vand(a[i],nb);c=vor(g,vand(p,c));}
 return vnot(c);
}
static void fused_vec_block(mf_vec *mem,const mf_vec *input){
 mf_vec r[9][64],tmp[64],cmp,mask;
 for(unsigned i=0;i<64;i++){r[0][i]=mem[i];r[1][i]=input[i];}
 (void)vadd(r[0],r[1],r[2]);
 for(unsigned i=0;i<64;i++)r[3][i]=vxor(r[1][i],r[0][i]);
 for(unsigned i=0;i<64;i++)r[4][i]=(i>=3)?r[2][i-3]:(mf_vec){0};
 cmp=vult(r[2],r[1]);
 mask=cmp;
 for(unsigned i=0;i<64;i++)r[6][i]=(mask&r[4][i])|(vnot(mask)&r[3][i]);
 (void)vadd(r[6],r[2],r[7]);
 for(unsigned i=0;i<64;i++)r[8][i]=vxor(r[1][i],r[7][i]);
 vsub(r[7],r[8],r[2]);
 for(unsigned i=0;i<64;i++){r[3][i]=vor(r[2][i],r[6][i]);r[4][i]=vand(r[3][i],r[8][i]);r[6][i]=(i+5<64)?r[4][i+5]:(mf_vec){0};}
 cmp=(mf_vec){0};for(unsigned i=0;i<64;i++)cmp=vor(cmp,vxor(r[6][i],r[7][i]));
 /* NE is a lane-wise all-ones/zero mask in bit plane zero. */
 r[5][0]=cmp;for(unsigned i=1;i<64;i++)r[5][i]=(mf_vec){0};
 for(unsigned i=0;i<64;i++)r[8][i]=(cmp&r[6][i])|(vnot(cmp)&r[4][i]);
 (void)vadd(r[8],r[7],tmp);for(unsigned i=0;i<64;i++)mem[i]=tmp[i];
}
static void scalar_block(uint64_t *mem,const uint64_t *input){
 uint64_t a=*mem,b=*input,x=a+b,y=b^a,z=x<<3,sel=(x<b)?z:y;
 uint64_t q=sel+x,w=b^q,d=q-w,e=d|sel,f=e&w,g=f>>5;
 uint64_t h=(g!=q)?g:f;*mem=h+q;
}
static int profile(unsigned tiles,unsigned rounds){
 size_t bytes=(size_t)64*tiles*sizeof(uint64_t),n=(size_t)tiles*64;
 uint64_t *initial=calloc(n,8),*input=calloc(n,8),*smem=calloc(n,8),*sin=calloc(n,8),*out=calloc(n,8);
 uint64_t *planes=calloc((size_t)64*tiles,8),*vinput=calloc((size_t)64*tiles,8);
 if(!initial||!input||!smem||!sin||!out||!planes||!vinput)return 0;
 uint64_t seed=UINT64_C(0x8d12e5a4c39b760f);
 for(size_t i=0;i<n;i++){initial[i]=rng(&seed);input[i]=rng(&seed);smem[i]=initial[i];sin[i]=input[i];}
 double p0=now_s();
 for(unsigned t=0;t<tiles;t++)for(unsigned b=0;b<64;b++){uint64_t pm=0,im=0;for(unsigned l=0;l<64;l++){uint64_t lane=UINT64_C(1)<<l;pm|=((initial[(size_t)t*64+l]>>b)&1u)?lane:0;im|=((input[(size_t)t*64+l]>>b)&1u)?lane:0;}planes[(size_t)b*tiles+t]=pm;vinput[(size_t)b*tiles+t]=im;}
 double p1=now_s();
 double v0=now_s();
 for(unsigned r=0;r<rounds;r++)for(unsigned t=0;t<tiles;t+=MF_VLANES){
  mf_vec state[64],in[64];for(unsigned b=0;b<64;b++){memcpy(&state[b],planes+(size_t)b*tiles+t,sizeof(mf_vec));memcpy(&in[b],vinput+(size_t)b*tiles+t,sizeof(mf_vec));}
  fused_vec_block(state,in);
  for(unsigned b=0;b<64;b++)memcpy(planes+(size_t)b*tiles+t,&state[b],sizeof(mf_vec));
 }
 double v1=now_s();
 double s0=now_s();for(unsigned r=0;r<rounds;r++)for(size_t i=0;i<n;i++)scalar_block(&smem[i],&sin[i]);double s1=now_s();
 for(unsigned t=0;t<tiles;t++)for(unsigned l=0;l<64;l++){uint64_t value=0,lane=UINT64_C(1)<<l;for(unsigned b=0;b<64;b++)if(planes[(size_t)b*tiles+t]&lane)value|=UINT64_C(1)<<b;out[(size_t)t*64+l]=value;}
 uint64_t hv=UINT64_C(0xcbf29ce484222325),hs=hv;
 for(size_t i=0;i<n;i++){if(out[i]!=smem[i]&&i<8)fprintf(stderr,"DIFF tile=%zu lane=%zu vector=%016" PRIx64 " scalar=%016" PRIx64 " initial=%016" PRIx64 " input=%016" PRIx64 "\\n",i/64,i%64,out[i],smem[i],initial[i],input[i]);hv=mix(hv,out[i]);hs=mix(hs,smem[i]);}
 sink^=hv^hs;int ok=hv==hs;
 double pack=p1-p0,vt=(v1-v0)+pack,st=s1-s0;
 printf("{\"type\":\"simd_tiles\",\"tiles\":%u,\"rounds\":%u,\"vector_lanes\":%d,\"vector\":\"%s\",\"pack_s\":%.9f,\"kernel_s\":%.9f,\"total_fp4_s\":%.9f,\"scalar_s\":%.9f,\"speedup\":%.3f,\"vector_checksum\":\"%016" PRIx64 "\",\"scalar_checksum\":\"%016" PRIx64 "\"}\n",tiles,rounds,MF_VLANES,MF_VECTOR,pack,v1-v0,vt,st,st/vt,hv,hs);
 free(initial);free(input);free(smem);free(sin);free(out);free(planes);free(vinput);(void)bytes;return ok;
}
int main(void){
 printf("{\"type\":\"header\",\"method\":\"FP4 bit-plane vector lanes span independent tiles; scalar reference executes identical 64-bit lane block\",\"vector_lanes\":%d,\"vector\":\"%s\"}\n",MF_VLANES,MF_VECTOR);
 if(!profile(MF_VLANES,12000)||!profile(16,2500)||!profile(128,700)){fputs("SIMD independent-tile checksum mismatch or tile count not vector aligned\n",stderr);return 1;}
 printf("{\"type\":\"summary\",\"status\":\"PASS\",\"sink\":\"%016" PRIx64 "\"}\n",(uint64_t)sink);return 0;
}
