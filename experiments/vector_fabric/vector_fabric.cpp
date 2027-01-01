#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>
namespace mvf {
enum class Kind:uint8_t{Rect=1,Ellipse=2};
struct Primitive{Kind kind;int32_t x,y,w,h;uint32_t color;};
struct Command{uint8_t opcode;uint8_t reserved[3]{};int32_t x,y,w,h;uint32_t color;};
static_assert(sizeof(Command)==24,"command wire record must remain 24 bytes");
struct Frame{int w,h;std::vector<uint32_t>pixels;Frame(int W,int H):w(W),h(H),pixels(static_cast<size_t>(W)*H,0xff101820u){}uint64_t checksum()const{uint64_t v=1469598103934665603ull;for(auto p:pixels){v^=p;v*=1099511628211ull;}return v;}};
static inline void paint(const Primitive&p,Frame&f,int y0,int y1){int l=std::max(0,p.x),r=std::min(f.w,p.x+p.w),t=std::max(y0,std::max(0,p.y)),b=std::min(y1,std::min(f.h,p.y+p.h));if(l>=r||t>=b)return;if(p.kind==Kind::Rect){for(int y=t;y<b;++y)std::fill(f.pixels.begin()+static_cast<size_t>(y)*f.w+l,f.pixels.begin()+static_cast<size_t>(y)*f.w+r,p.color);return;}float rx=p.w*.5f,ry=p.h*.5f,cx=p.x+rx,cy=p.y+ry;for(int y=t;y<b;++y)for(int x=l;x<r;++x){float dx=(x+.5f-cx)/rx,dy=(y+.5f-cy)/ry;if(dx*dx+dy*dy<=1.f)f.pixels[static_cast<size_t>(y)*f.w+x]=p.color;}}
static void render(const std::vector<Primitive>&s,Frame&f,unsigned n){n=std::max(1u,std::min(n,static_cast<unsigned>(f.h)));std::vector<std::thread>pool;for(unsigned i=0;i<n;++i){int y0=static_cast<int>((static_cast<uint64_t>(f.h)*i)/n),y1=static_cast<int>((static_cast<uint64_t>(f.h)*(i+1))/n);pool.emplace_back([&,y0,y1]{for(const auto&p:s)paint(p,f,y0,y1);});}for(auto&t:pool)t.join();}
static std::vector<Command>encode(const std::vector<Primitive>&s){std::vector<Command>v;v.reserve(s.size());for(auto&p:s){Command c{};c.opcode=static_cast<uint8_t>(p.kind);c.x=p.x;c.y=p.y;c.w=p.w;c.h=p.h;c.color=p.color;v.push_back(c);}return v;}
static bool decode(const std::vector<Command>&v,std::vector<Primitive>&s){s.clear();s.reserve(v.size());for(auto&c:v){if((c.opcode!=1&&c.opcode!=2)||c.w<=0||c.h<=0)return false;s.push_back({static_cast<Kind>(c.opcode),c.x,c.y,c.w,c.h,c.color});}return true;}
static std::vector<Primitive>scene(int w,int h,int count){std::vector<Primitive>s;s.reserve(count);uint32_t q=0x9e3779b9u;auto rnd=[&]{q^=q<<13;q^=q>>17;q^=q<<5;return q;};for(int i=0;i<count;++i){int pw=5+rnd()%20,ph=5+rnd()%20,x=rnd()%std::max(1,w-pw),y=rnd()%std::max(1,h-ph);s.push_back({(i&1)?Kind::Rect:Kind::Ellipse,x,y,pw,ph,0xff000000u|(rnd()&0xffffffu)});}return s;}
static double median(std::vector<double>v){std::sort(v.begin(),v.end());return v[v.size()/2];}
static double bench(const std::vector<Primitive>&s,int w,int h,unsigned n,bool vec,int reps){auto cmds=vec?encode(s):std::vector<Command>{};std::vector<double>times;for(int r=0;r<reps+1;++r){Frame f(w,h);auto a=std::chrono::steady_clock::now();if(vec){std::vector<Primitive>d;if(!decode(cmds,d))std::abort();render(d,f,n);}else render(s,f,n);auto b=std::chrono::steady_clock::now();if(r)times.push_back(std::chrono::duration<double,std::milli>(b-a).count());}return median(times);}
static void run(int w,int h,int count,unsigned n,int reps){auto s=scene(w,h,count);Frame ref(w,h),mt(w,h),vf(w,h);render(s,ref,1);render(s,mt,n);auto cmds=encode(s);std::vector<Primitive>d;if(!decode(cmds,d))std::exit(3);render(d,vf,n);auto sum=ref.checksum();if(mt.checksum()!=sum||vf.checksum()!=sum){std::cerr<<"checksum mismatch\n";std::exit(4);}double one=bench(s,w,h,1,false,reps),multi=bench(s,w,h,n,false,reps),vector=bench(s,w,h,n,true,reps);std::cout<<w<<"x"<<h<<","<<count<<","<<n<<","<<std::fixed<<std::setprecision(3)<<one<<","<<multi<<","<<vector<<","<<std::setprecision(2)<<multi/vector<<","<<cmds.size()*sizeof(Command)<<","<<static_cast<uint64_t>(w)*h*4<<","<<std::hex<<std::setw(16)<<std::setfill('0')<<sum<<std::setfill(' ')<<std::dec<<"\n";}
}
int main(int argc,char**argv){unsigned n=std::max(1u,std::thread::hardware_concurrency());int reps=5;bool quick=false;for(int i=1;i<argc;++i){std::string a=argv[i];if(a=="--threads"&&i+1<argc)n=std::stoul(argv[++i]);else if(a=="--reps"&&i+1<argc)reps=std::max(3,std::stoi(argv[++i]));else if(a=="--quick")quick=true;else if(a=="--help"){std::cout<<"--threads N --reps N --quick\n";return 0;}else return 2;}std::cout<<"resolution,primitives,threads,direct_1t_ms,direct_mt_ms,vector_decode_mt_ms,direct_mt_over_vector,command_bytes,rgba_frame_bytes,checksum\n";if(quick){mvf::run(640,360,300,n,reps);mvf::run(1280,720,700,n,reps);}else{mvf::run(640,360,512,n,reps);mvf::run(1280,720,1200,n,reps);mvf::run(1920,1080,2400,n,reps);mvf::run(3840,2160,4800,n,reps);}return 0;}