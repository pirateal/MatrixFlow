#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <inttypes.h>
#define MEM 256
#define REGS 8
typedef enum { FP4=0, HEX=1, MD=2 } Arch;
typedef struct { uint8_t regs[8], ram[256]; } FP4State;
typedef struct { uint8_t regs[4][4], ram[16][16]; } HexState;
typedef struct { uint8_t regs[2][2][4], ram[2][16][16]; } MDState;
typedef struct { Arch arch; union { FP4State fp4; HexState hex; MDState md; } u; } CPU;
typedef struct { int op,a,b,c,d; } Ins;
enum { LOADi, LOAD, STORE, ADD, ADD4, XOR, CMP, JNZ, HALT };
static const Ins program[]={{LOADi,0,0x2d,0,0},{LOADi,1,0x13,0,0},{ADD,2,0,1,0},{XOR,3,2,0,0},{STORE,42,3,0,0},{LOAD,4,42,0,0},{ADD,5,4,1,0},{CMP,6,5,5,0},{JNZ,6,10,0,0},{LOADi,7,0xee,0,0},{HALT,0,0,0,0}};
static const Ins not_taken[]={{LOADi,0,0,0,0},{JNZ,0,3,0,0},{LOADi,1,0x5a,0,0},{HALT,0,0,0,0}};
static const Ins lane_add_one[]={{ADD4,2,3,0,1},{HALT,0,0,0,0}};
static inline uint8_t ng(const uint8_t*p,unsigned n){uint8_t v=p[n>>1];return (uint8_t)((n&1)?v>>4:v&15);}
static inline void ns(uint8_t*p,unsigned n,uint8_t v){unsigned i=n>>1;v&=15;if(n&1)p[i]=(uint8_t)((p[i]&15)|(v<<4));else p[i]=(uint8_t)((p[i]&240)|v);}
static inline uint8_t rg(const CPU*c,unsigned i){switch(c->arch){case FP4:return(uint8_t)(ng(c->u.fp4.regs,2*i)|(ng(c->u.fp4.regs,2*i+1)<<4));case HEX:{unsigned a=2*i,b=a+1;return(uint8_t)(c->u.hex.regs[a/4][a%4]|(c->u.hex.regs[b/4][b%4]<<4));}default:{unsigned a=2*i,b=a+1;return(uint8_t)(c->u.md.regs[a/8][(a/4)%2][a%4]|(c->u.md.regs[b/8][(b/4)%2][b%4]<<4));}}}
static inline void rs(CPU*c,unsigned i,uint8_t v){switch(c->arch){case FP4:ns(c->u.fp4.regs,2*i,v);ns(c->u.fp4.regs,2*i+1,v>>4);break;case HEX:{unsigned a=2*i,b=a+1;c->u.hex.regs[a/4][a%4]=v&15;c->u.hex.regs[b/4][b%4]=v>>4;break;}default:{unsigned a=2*i,b=a+1;c->u.md.regs[a/8][(a/4)%2][a%4]=v&15;c->u.md.regs[b/8][(b/4)%2][b%4]=v>>4;break;}}}
static inline uint8_t mg(const CPU*c,unsigned a){switch(c->arch){case FP4:return(uint8_t)(ng(c->u.fp4.ram,2*a)|(ng(c->u.fp4.ram,2*a+1)<<4));case HEX:return c->u.hex.ram[a>>4][a&15];default:return(uint8_t)(c->u.md.ram[(2*a)/256][((2*a)/16)%16][(2*a)%16]|(c->u.md.ram[(2*a+1)/256][((2*a+1)/16)%16][(2*a+1)%16]<<4));}}
static inline void ms(CPU*c,unsigned a,uint8_t v){switch(c->arch){case FP4:ns(c->u.fp4.ram,2*a,v);ns(c->u.fp4.ram,2*a+1,v>>4);break;case HEX:c->u.hex.ram[a>>4][a&15]=v;break;default:c->u.md.ram[(2*a)/256][((2*a)/16)%16][(2*a)%16]=v&15;c->u.md.ram[(2*a+1)/256][((2*a+1)/16)%16][(2*a+1)%16]=v>>4;break;}}
static inline uint8_t add8(uint8_t a,uint8_t b){unsigned lo=(a&15)+(b&15),hi=(a>>4)+(b>>4)+(lo>>4);return(uint8_t)(((hi&15)<<4)|(lo&15));}
static uint64_t run(CPU*c,const Ins*p,size_t n,uint64_t reps){uint64_t done=0;for(uint64_t r=0;r<reps;r++){size_t pc=0;while(pc<n){Ins x=p[pc];done++;switch(x.op){case LOADi:rs(c,x.a,(uint8_t)x.b);break;case LOAD:rs(c,x.a,mg(c,(unsigned)x.b));break;case STORE:ms(c,(unsigned)x.a,rg(c,x.b));break;case ADD:rs(c,x.a,add8(rg(c,x.b),rg(c,x.c)));break;
case ADD4:{unsigned av=rg(c,(unsigned)x.c),bv=rg(c,(unsigned)x.d);unsigned lo=(av&15u)+(bv&15u),hi=(av>>4)+(bv>>4);uint8_t sum=(uint8_t)(((hi&15u)<<4)|(lo&15u));uint8_t flags=(uint8_t)((lo>>4)|((hi>>4)<<1));rs(c,(unsigned)x.a,sum);rs(c,(unsigned)x.b,flags);break;}case XOR:rs(c,x.a,(uint8_t)(rg(c,x.b)^rg(c,x.c)));break;case CMP:rs(c,x.a,(uint8_t)(rg(c,x.b)==rg(c,x.c)));break;case JNZ:if(rg(c,x.a)){pc=(size_t)x.b;continue;}break;case HALT:pc=n;continue;default:abort();}pc++;}}return done;}
static uint64_t hash_state(const CPU*c){uint64_t h=1469598103934665603ULL;for(unsigned i=0;i<REGS;i++){h^=rg(c,i);h*=1099511628211ULL;}for(unsigned i=0;i<MEM;i++){h^=mg(c,i);h*=1099511628211ULL;}return h;}
static double seconds(void){struct timespec t;timespec_get(&t,TIME_UTC);return(double)t.tv_sec+(double)t.tv_nsec/1e9;}
static void init(CPU*c,Arch a){memset(c,0,sizeof(*c));c->arch=a;}
static int verify(void){
    uint64_t expected=0;
    for(int a=0;a<3;a++){
        CPU c; init(&c,(Arch)a);
        if(run(&c,program,sizeof(program)/sizeof(program[0]),1)!=10 ||
           rg(&c,2)!=0x40 || rg(&c,3)!=0x6d || mg(&c,42)!=0x6d ||
           rg(&c,4)!=0x6d || rg(&c,5)!=0x80 || rg(&c,6)!=1 || rg(&c,7)!=0) return 0;
        run(&c,not_taken,sizeof(not_taken)/sizeof(not_taken[0]),1);
        if(rg(&c,1)!=0x5a) return 0;
        for(unsigned av=0;av<256;av++){
            for(unsigned bv=0;bv<256;bv++){
                rs(&c,0,(uint8_t)av);
                rs(&c,1,(uint8_t)bv);
                if(run(&c,lane_add_one,sizeof(lane_add_one)/sizeof(lane_add_one[0]),1)!=2) return 0;
                unsigned lo=(av&15u)+(bv&15u);
                unsigned hi=(av>>4)+(bv>>4);
                uint8_t expected_sum=(uint8_t)(((hi&15u)<<4)|(lo&15u));
                uint8_t expected_flags=(uint8_t)((lo>>4)|((hi>>4)<<1));
                if(rg(&c,2)!=expected_sum || rg(&c,3)!=expected_flags || (rg(&c,3)&0xfcu)!=0) return 0;
            }
        }
        uint64_t h=hash_state(&c);
        if(a==0) expected=h;
        else if(h!=expected) return 0;
    }
    return 1;
}
static const char*names[]={"fp4","hex","multidimensional"};
int main(int argc,char**argv){uint64_t iterations=1000000;unsigned repeats=3;for(int i=1;i<argc;i++){if(!strcmp(argv[i],"--iterations")&&i+1<argc)iterations=strtoull(argv[++i],0,10);else if(!strcmp(argv[i],"--repeats")&&i+1<argc)repeats=(unsigned)strtoul(argv[++i],0,10);else{fprintf(stderr,"usage: %s [--iterations N] [--repeats N]\n",argv[0]);return 2;}}if(!iterations||!repeats||repeats>32||!verify()){fprintf(stderr,"invalid options or correctness verification failed\n");return 1;}printf("{\n  \"schema\":\"matrixflow-native-three-architecture-v1\",\n  \"compiler\":\"%s\",\n  \"iterations\":%" PRIu64 ",\n  \"repeats\":%u,\n  \"correctness\":\"passed\",\n  \"fp4_lane_exhaustive_pairs\":65536,\n  \"benchmarks\":[\n",__VERSION__,iterations,repeats);for(int a=0;a<3;a++){double rates[32];uint64_t count=0,h=0;for(unsigned r=0;r<repeats;r++){CPU c;init(&c,(Arch)a);double t=seconds();count=run(&c,program,sizeof(program)/sizeof(program[0]),iterations);double dt=seconds()-t;if(dt<=0)dt=1e-9;rates[r]=(double)count/dt;h=hash_state(&c);}for(unsigned i=0;i<repeats;i++)for(unsigned j=i+1;j<repeats;j++)if(rates[j]<rates[i]){double v=rates[i];rates[i]=rates[j];rates[j]=v;}double med=repeats&1?rates[repeats/2]:(rates[repeats/2-1]+rates[repeats/2])/2;printf("    {\"architecture\":\"%s\",\"instructions\":%" PRIu64 ",\"median_instructions_per_second\":%.2f,\"median_programs_per_second\":%.2f,\"state_checksum\":\"%016" PRIx64 "\"}%s\n",names[a],count,med,med/10,h,a==2?"":",");}puts("  ]\n}");return 0;}
