#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace mvf {
enum class Kind : uint8_t { Rect=1, Ellipse=2 };
struct Primitive { Kind kind; int x,y,w,h; uint32_t color; };
struct Frame {
  int w,h; std::vector<uint32_t> pixels;
  Frame(int W,int H):w(W),h(H),pixels(static_cast<size_t>(W)*H,0xff101820u){}
  uint64_t checksum() const {
    uint64_t v=1469598103934665603ull;
    for(uint32_t p:pixels){v^=p;v*=1099511628211ull;}
    return v;
  }
};
static inline void paint(const Primitive& p, Frame& f, int x0,int y0,int x1,int y1) {
  int l=std::max(x0,std::max(0,p.x)), r=std::min(x1,std::min(f.w,p.x+p.w));
  int t=std::max(y0,std::max(0,p.y)), b=std::min(y1,std::min(f.h,p.y+p.h));
  if(l>=r||t>=b)return;
  if(p.kind==Kind::Rect){
    for(int y=t;y<b;++y) std::fill(f.pixels.begin()+static_cast<size_t>(y)*f.w+l,
      f.pixels.begin()+static_cast<size_t>(y)*f.w+r,p.color);
  } else {
    const float rx=p.w*.5f, ry=p.h*.5f, cx=p.x+rx, cy=p.y+ry;
    for(int y=t;y<b;++y)for(int x=l;x<r;++x){
      float dx=(x+.5f-cx)/rx,dy=(y+.5f-cy)/ry;
      if(dx*dx+dy*dy<=1.f)f.pixels[static_cast<size_t>(y)*f.w+x]=p.color;
    }
  }
}
static std::vector<Primitive> make_scene(int w,int h,int count,int profile) {
  std::vector<Primitive> s; s.reserve(count); uint32_t q=0x9e3779b9u;
  auto rnd=[&](){q^=q<<13;q^=q>>17;q^=q<<5;return q;};
  for(int i=0;i<count;++i){
    int pw,ph,x,y;
    if(profile==0){pw=8+rnd()%24;ph=8+rnd()%24;x=rnd()%std::max(1,w-pw);y=rnd()%std::max(1,h-ph);}
    else if(profile==1){pw=24+rnd()%100;ph=24+rnd()%100;x=rnd()%std::max(1,w-pw);y=rnd()%std::max(1,h-ph);}
    else {pw=std::max(16,w/2+static_cast<int>(rnd()%std::max(1u,static_cast<unsigned>(w/3))));ph=std::max(16,h/2+static_cast<int>(rnd()%std::max(1u,static_cast<unsigned>(h/3))));pw=std::min(pw,w);ph=std::min(ph,h);x=rnd()%std::max(1,w-pw+1);y=rnd()%std::max(1,h-ph+1);}
    s.push_back({(i&1)?Kind::Rect:Kind::Ellipse,x,y,pw,ph,0xff000000u|(rnd()&0xffffffu)});
  }
  return s;
}
static void direct_render(const std::vector<Primitive>& s,Frame& f,unsigned workers){
  workers=std::max(1u,std::min(workers,static_cast<unsigned>(f.h)));
  std::vector<std::thread> ts;
  for(unsigned i=0;i<workers;++i){
    int y0=static_cast<int>((static_cast<uint64_t>(f.h)*i)/workers);
    int y1=static_cast<int>((static_cast<uint64_t>(f.h)*(i+1))/workers);
    ts.emplace_back([&,y0,y1]{for(const auto&p:s)paint(p,f,0,y0,f.w,y1);});
  }
  for(auto&t:ts)t.join();
}
struct TileResult { double bin_ms=0,render_ms=0; size_t refs=0,nonempty=0; };
static TileResult tile_render(const std::vector<Primitive>& s,Frame& f,unsigned workers,int tile_size){
  const int cols=(f.w+tile_size-1)/tile_size, rows=(f.h+tile_size-1)/tile_size;
  std::vector<std::vector<uint32_t>> bins(static_cast<size_t>(cols)*rows);
  auto a=std::chrono::steady_clock::now();
  for(uint32_t i=0;i<s.size();++i){
    const auto&p=s[i];
    int l=std::max(0,p.x),t=std::max(0,p.y),r=std::min(f.w,p.x+p.w),b=std::min(f.h,p.y+p.h);
    if(l>=r||t>=b)continue;
    int tx0=l/tile_size,ty0=t/tile_size,tx1=(r-1)/tile_size,ty1=(b-1)/tile_size;
    for(int ty=ty0;ty<=ty1;++ty)for(int tx=tx0;tx<=tx1;++tx)
      bins[static_cast<size_t>(ty)*cols+tx].push_back(i);
  }
  auto b=std::chrono::steady_clock::now();
  TileResult out;
  out.bin_ms=std::chrono::duration<double,std::milli>(b-a).count();
  for(const auto&v:bins){out.refs+=v.size();if(!v.empty())++out.nonempty;}
  std::atomic<size_t> next{0}; const size_t total=bins.size();
  workers=std::max(1u,std::min(workers,static_cast<unsigned>(total)));
  std::vector<std::thread> ts;
  for(unsigned k=0;k<workers;++k)ts.emplace_back([&]{
    for(;;){
      size_t id=next.fetch_add(1,std::memory_order_relaxed);if(id>=total)break;
      const auto&list=bins[id];if(list.empty())continue;
      int tx=static_cast<int>(id%cols),ty=static_cast<int>(id/cols);
      int x0=tx*tile_size,y0=ty*tile_size,x1=std::min(f.w,x0+tile_size),y1=std::min(f.h,y0+tile_size);
      for(uint32_t index:list)paint(s[index],f,x0,y0,x1,y1);
    }
  });
  for(auto&t:ts)t.join();
  auto c=std::chrono::steady_clock::now();
  out.render_ms=std::chrono::duration<double,std::milli>(c-b).count();
  return out;
}
static double median(std::vector<double> v){std::sort(v.begin(),v.end());return v[v.size()/2];}
static void run_case(int w,int h,int count,unsigned workers,int profile,int reps,int tile_size){
  auto s=make_scene(w,h,count,profile);Frame ref(w,h);direct_render(s,ref,workers);uint64_t expected=ref.checksum();
  std::vector<double> direct,bin,render,total;TileResult last;
  for(int r=0;r<reps+1;++r){
    Frame d(w,h);auto a=std::chrono::steady_clock::now();direct_render(s,d,workers);auto z=std::chrono::steady_clock::now();
    if(d.checksum()!=expected){std::cerr<<"direct checksum mismatch\n";std::exit(5);}
    Frame t(w,h);auto q=std::chrono::steady_clock::now();last=tile_render(s,t,workers,tile_size);auto e=std::chrono::steady_clock::now();
    if(t.checksum()!=expected){std::cerr<<"tile checksum mismatch tile="<<tile_size<<"\n";std::exit(6);}
    if(r){direct.push_back(std::chrono::duration<double,std::milli>(z-a).count());bin.push_back(last.bin_ms);render.push_back(last.render_ms);total.push_back(std::chrono::duration<double,std::milli>(e-q).count());}
  }
  double dm=median(direct),bm=median(bin),rm=median(render),tm=median(total);
  std::cout<<w<<"x"<<h<<","<<count<<","<<profile<<","<<workers<<","<<tile_size<<","
    <<std::fixed<<std::setprecision(3)<<dm<<","<<bm<<","<<rm<<","<<tm<<","
    <<std::setprecision(3)<<dm/tm<<","<<last.nonempty<<","<<last.refs<<","
    <<std::hex<<std::setw(16)<<std::setfill('0')<<expected<<std::setfill(' ')<<std::dec<<"\n";
}
}
int main(int argc,char**argv){
  unsigned workers=std::max(1u,std::thread::hardware_concurrency());int reps=5;bool quick=false;
  for(int i=1;i<argc;++i){std::string a=argv[i];if(a=="--threads"&&i+1<argc)workers=std::stoul(argv[++i]);else if(a=="--reps"&&i+1<argc)reps=std::max(3,std::stoi(argv[++i]));else if(a=="--quick")quick=true;else if(a=="--help"){std::cout<<"--threads N --reps N --quick\n";return 0;}else return 2;}
  std::cout<<"resolution,primitives,profile,threads,tile_px,direct_mt_ms,bin_ms,tile_render_ms,tile_total_ms,direct_over_tile,nonempty_tiles,primitive_tile_refs,checksum\n";
  const int sizes[]={32,64,128,256};
  const int widths[4]={640,1280,1920,3840},heights[4]={360,720,1080,2160},counts[4]={500,1400,3200,8000};
  int limit=quick?1:4;
  for(int r=0;r<limit;++r)for(int profile=0;profile<(quick?1:3);++profile)for(int tile:sizes)
    mvf::run_case(widths[r],heights[r],counts[r],workers,profile,reps,tile);
  return 0;
}
