#define _POSIX_C_SOURCE 200809L
#define main matrixflow_adapter_correctness_main
#include "matrixflow_tcg_fp4_adapter.c"
#undef main
#include <time.h>
#if defined(__x86_64__)
#define MF_VECTOR_HINT "x86-64 compiler auto-vectorization (target-dependent)"
#define MF_EXPECTED_LANES 4
#elif defined(__aarch64__)
#define MF_VECTOR_HINT "AArch64 compiler auto-vectorization (target-dependent)"
#define MF_EXPECTED_LANES 2
#else
#define MF_VECTOR_HINT "portable scalar compiler fallback"
#define MF_EXPECTED_LANES 1
#endif
static volatile uint64_t sink;
static double now_s(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return(double)t.tv_sec+(double)t.tv_nsec*1e-9;}
static uint64_t mix(uint64_t h,uint64_t x){h^=x+UINT64_C(0x9e3779b97f4a7c15)+(h<<6)+(h>>2);return h;}
#define R(k,b,t) r[((size_t)(k)*64u+(b))*tiles+(t)]
static void add_planes(const uint64_t*a,const uint64_t*b,uint64_t*out,unsigned tiles){
 uint64_t c[128]={0};for(unsigned bit=0;bit<64;bit++)for(unsigned t=0;t<tiles;t++){uint64_t av=a[(size_t)bit*tiles+t],bv=b[(size_t)bit*tiles+t],p=av^bv,g=av&bv;out[(size_t)bit*tiles+t]=p^c[t];c[t]=g|(p&c[t]);}
}
static void sub_planes(const uint64_t*a,const uint64_t*b,uint64_t*out,unsigned tiles){
 uint64_t c[128];for(unsigned t=0;t<tiles;t++)c[t]=UINT64_MAX;
 for(unsigned bit=0;bit<64;bit++)for(unsigned t=0;t<tiles;t++){uint64_t av=a[(size_t)bit*tiles+t],nb=~b[(size_t)bit*tiles+t],p=av^nb,g=av&nb;out[(size_t)bit*tiles+t]=p^c[t];c[t]=g|(p&c[t]);}
}
static void ult_planes(const uint64_t*a,const uint64_t*b,uint64_t*out,unsigned tiles){
 uint64_t c[128];for(unsigned t=0;t<tiles;t++)c[t]=UINT64_MAX;
 for(unsigned bit=0;bit<64;bit++)for(unsigned t=0;t<tiles;t++){uint64_t av=a[(size_t)bit*tiles+t],nb=~b[(size_t)bit*tiles+t],p=av^nb,g=av&nb;c[t]=g|(p&c[t]);}
 for(unsigned t=0;t<tiles;t++)out[t]=~c[t];
}
static void fused_tile_block(uint64_t*state,const uint64_t*input,uint64_t*r,unsigned tiles){
 for(unsigned bit=0;bit<64;bit++)for(unsigned t=0;t<tiles;t++){R(0,bit,t)=state[(size_t)bit*tiles+t];R(1,bit,t)=input[(size_t)bit*tiles+t];}
 add_planes(&R(0,0,0),&R(1,0,0),&R(2,0,0),tiles);
 for(unsigned bit=0;bit<64;bit++)for(unsigned t=0;t<tiles;t++)R(3,bit,t)=R(1,bit,t)^R(0,bit,t);
 for(unsigned bit=0;bit<64;bit++)for(unsigned t=0;t<tiles;t++)R(4,bit,t)=bit>=3?R(2,bit-3,t):0;
 ult_planes(&R(2,0,0),&R(1,0,0),&R(5,0,0),tiles);
 for(unsigned bit=0;bit<64;bit++)for(unsigned t=0;t<tiles;t++){uint64_t m=R(5,0,t);R(6,bit,t)=(m&R(4,bit,t))|(~m&R(3,bit,t));}
 add_planes(&R(6,0,0),&R(2,0,0),&R(7,0,0),tiles);
 for(unsigned bit=0;bit<64;bit++)for(unsigned t=0;t<tiles;t++)R(8,bit,t)=R(1,bit,t)^R(7,bit,t);
 sub_planes(&R(7,0,0),&R(8,0,0),&R(2,0,0),tiles);
 for(unsigned bit=0;bit<64;bit++)for(unsigned t=0;t<tiles;t++){R(3,bit,t)=R(2,bit,t)|R(6,bit,t);R(4,bit,t)=R(3,bit,t)&R(8,bit,t);}
 for(unsigned bit=0;bit<64;bit++)for(unsigned t=0;t<tiles;t++)R(6,bit,t)=bit+5<64?R(4,bit+5,t):0;
 for(unsigned t=0;t<tiles;t++){uint64_t d=0;for(unsigned bit=0;bit<64;bit++)d|=R(6,bit,t)^R(7,bit,t);R(5,0,t)=d;}
 for(unsigned bit=1;bit<64;bit++)for(unsigned t=0;t<tiles;t++)R(5,bit,t)=0;
 for(unsigned bit=0;bit<64;bit++)for(unsigned t=0;t<tiles;t++){uint64_t m=R(5,0,t);R(8,bit,t)=(m&R(6,bit,t))|(~m&R(4,bit,t));}
 add_planes(&R(8,0,0),&R(7,0,0),state,tiles);
}
static void scalar_block(uint64_t*mem,const uint64_t*input){
 uint64_t a=*mem,b=*input,x=a+b,y=b^a,z=x<<3,sel=(x<b)?z:y;
 uint64_t q=sel+x,w=b^q,d=q-w,e=d|sel,f=e&w,g=f>>5;
 uint64_t h=(g!=q)?g:f;*mem=h+q;
}
static int profile(unsigned tiles,unsigned rounds){
 size_t n=(size_t)tiles*64;
 uint64_t *initial=calloc(n,8),*input=calloc(n,8),*smem=calloc(n,8),*sin=calloc(n,8),*out=calloc(n,8);
 uint64_t *planes=calloc((size_t)64*tiles,8),*vinput=calloc((size_t)64*tiles,8),*scratch=calloc((size_t)9*64*tiles,8);
 if(!initial||!input||!smem||!sin||!out||!planes||!vinput||!scratch)return 0;
 uint64_t seed=UINT64_C(0x8d12e5a4c39b760f);
 for(size_t i=0;i<n;i++){initial[i]=rng(&seed);input[i]=rng(&seed);smem[i]=initial[i];sin[i]=input[i];}
 double p0=now_s();
 for(unsigned t=0;t<tiles;t++)for(unsigned bit=0;bit<64;bit++){uint64_t pm=0,im=0;for(unsigned l=0;l<64;l++){uint64_t lane=UINT64_C(1)<<l;pm|=((initial[(size_t)t*64+l]>>bit)&1u)?lane:0;im|=((input[(size_t)t*64+l]>>bit)&1u)?lane:0;}planes[(size_t)bit*tiles+t]=pm;vinput[(size_t)bit*tiles+t]=im;}
 double p1=now_s();
 double v0=now_s();for(unsigned round=0;round<rounds;round++)fused_tile_block(planes,vinput,scratch,tiles);double v1=now_s();
 double s0=now_s();for(unsigned round=0;round<rounds;round++)for(size_t i=0;i<n;i++)scalar_block(&smem[i],&sin[i]);double s1=now_s();
 for(unsigned t=0;t<tiles;t++)for(unsigned l=0;l<64;l++){uint64_t value=0,lane=UINT64_C(1)<<l;for(unsigned bit=0;bit<64;bit++)if(planes[(size_t)bit*tiles+t]&lane)value|=UINT64_C(1)<<bit;out[(size_t)t*64+l]=value;}
 uint64_t hv=UINT64_C(0xcbf29ce484222325),hs=hv;for(size_t i=0;i<n;i++){hv=mix(hv,out[i]);hs=mix(hs,smem[i]);}
 sink^=hv^hs;int ok=hv==hs;double pack=p1-p0,vt=(v1-v0)+pack,st=s1-s0;
 printf("{\"type\":\"simd_tiles\",\"tiles\":%u,\"rounds\":%u,\"expected_vector_lanes\":%d,\"vectorization\":\"%s\",\"pack_s\":%.9f,\"kernel_s\":%.9f,\"total_fp4_s\":%.9f,\"scalar_s\":%.9f,\"speedup\":%.3f,\"vector_checksum\":\"%016" PRIx64 "\",\"scalar_checksum\":\"%016" PRIx64 "\"}\n",tiles,rounds,MF_EXPECTED_LANES,MF_VECTOR_HINT,pack,v1-v0,vt,st,st/vt,hv,hs);
 free(initial);free(input);free(smem);free(sin);free(out);free(planes);free(vinput);free(scratch);return ok;
}
int main(void){
 printf("{\"type\":\"header\",\"method\":\"plane-major tile arrays; inner tile loops permit compiler SIMD while carry remains independent per tile\",\"expected_vector_lanes\":%d,\"vectorization\":\"%s\"}\n",MF_EXPECTED_LANES,MF_VECTOR_HINT);
 if(!profile(1,12000)||!profile(16,2500)||!profile(128,700)){fputs("SIMD tile checksum mismatch\n",stderr);return 1;}
 printf("{\"type\":\"summary\",\"status\":\"PASS\",\"sink\":\"%016" PRIx64 "\"}\n",(uint64_t)sink);return 0;
}
