#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace mvf {
using Clock=std::chrono::steady_clock;
enum class Kind:uint8_t{Rect=1,Ellipse=2};
struct Primitive{Kind kind;int x,y,w,h;uint32_t color;};
struct Frame{
 int w,h;std::vector<uint32_t> pixels;
 Frame(int W,int H):w(W),h(H),pixels(static_cast<size_t>(W)*H,0xff101820u){}
 uint64_t checksum()const{uint64_t v=1469598103934665603ull;for(uint32_t p:pixels){v^=p;v*=1099511628211ull;}return v;}
};
static void paint(const Primitive&p,Frame&f,int x0,int y0,int x1,int y1){
 int l=std::max(x0,std::max(0,p.x)),r=std::min(x1,std::min(f.w,p.x+p.w));
 int t=std::max(y0,std::max(0,p.y)),b=std::min(y1,std::min(f.h,p.y+p.h));if(l>=r||t>=b)return;
 if(p.kind==Kind::Rect){for(int y=t;y<b;++y)std::fill(f.pixels.begin()+static_cast<size_t>(y)*f.w+l,f.pixels.begin()+static_cast<size_t>(y)*f.w+r,p.color);}
 else{const float rx=p.w*.5f,ry=p.h*.5f,cx=p.x+rx,cy=p.y+ry;for(int y=t;y<b;++y)for(int x=l;x<r;++x){float dx=(x+.5f-cx)/rx,dy=(y+.5f-cy)/ry;if(dx*dx+dy*dy<=1.f)f.pixels[static_cast<size_t>(y)*f.w+x]=p.color;}}
}
static std::vector<Primitive> make_scene(int w,int h,int count,int profile){
 std::vector<Primitive>s;s.reserve(count);uint32_t q=0x9e3779b9u;auto rnd=[&](){q^=q<<13;q^=q>>17;q^=q<<5;return q;};
 for(int i=0;i<count;++i){int pw,ph,x,y;if(profile==0){pw=8+rnd()%24;ph=8+rnd()%24;x=rnd()%std::max(1,w-pw);y=rnd()%std::max(1,h-ph);}else if(profile==1){pw=24+rnd()%100;ph=24+rnd()%100;x=rnd()%std::max(1,w-pw);y=rnd()%std::max(1,h-ph);}else{pw=48+rnd()%96;ph=48+rnd()%96;x=w/4+rnd()%std::max(1,w/2-pw+1);y=h/4+rnd()%std::max(1,h/2-ph+1);}s.push_back({(i&1)?Kind::Rect:Kind::Ellipse,x,y,pw,ph,0xff000000u|(rnd()&0xffffffu)});}
 return s;
}
class WorkerPool{
 std::vector<std::thread> threads;std::mutex mutex;std::condition_variable wake,done;
 std::function<void(size_t)> task;std::atomic<size_t> next{0};size_t total=0,pending=0;uint64_t generation=0;bool stopping=false;
 void worker(){uint64_t seen=0;for(;;){std::unique_lock<std::mutex> lock(mutex);wake.wait(lock,[&]{return stopping||generation!=seen;});if(stopping)return;seen=generation;lock.unlock();
   for(;;){size_t i=next.fetch_add(1,std::memory_order_relaxed);if(i>=total)break;task(i);}
   lock.lock();if(--pending==0)done.notify_one();
 }}
public:
 explicit WorkerPool(unsigned n){n=std::max(1u,n);threads.reserve(n);for(unsigned i=0;i<n;++i)threads.emplace_back([this]{worker();});}
 WorkerPool(const WorkerPool&)=delete;WorkerPool&operator=(const WorkerPool&)=delete;
 ~WorkerPool(){{std::lock_guard<std::mutex>l(mutex);stopping=true;}wake.notify_all();for(auto&t:threads)t.join();}
 unsigned size()const{return static_cast<unsigned>(threads.size());}
 template<class F>void parallel_for(size_t count,F&&fn){if(!count)return;std::unique_lock<std::mutex> lock(mutex);task=std::forward<F>(fn);total=count;next.store(0,std::memory_order_relaxed);pending=threads.size();++generation;wake.notify_all();done.wait(lock,[&]{return pending==0;});task=nullptr;}
};
struct Bins{int cols,rows,tile;std::vector<std::vector<uint32_t>> lists;size_t refs=0,nonempty=0;double build_ms=0;};
static Bins build_bins(const std::vector<Primitive>&s,const Frame&f,int tile){
 Bins b;b.tile=tile;b.cols=(f.w+tile-1)/tile;b.rows=(f.h+tile-1)/tile;b.lists.resize(static_cast<size_t>(b.cols)*b.rows);auto a=Clock::now();
 for(uint32_t i=0;i<s.size();++i){const auto&p=s[i];int l=std::max(0,p.x),t=std::max(0,p.y),r=std::min(f.w,p.x+p.w),z=std::min(f.h,p.y+p.h);if(l>=r||t>=z)continue;int x0=l/tile,y0=t/tile,x1=(r-1)/tile,y1=(z-1)/tile;for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x)b.lists[static_cast<size_t>(y)*b.cols+x].push_back(i);}
 auto e=Clock::now();b.build_ms=std::chrono::duration<double,std::milli>(e-a).count();for(auto&v:b.lists){b.refs+=v.size();if(!v.empty())++b.nonempty;}return b;
}
static double render_pool(const std::vector<Primitive>&s,Frame&f,const Bins&b,WorkerPool&pool){
 auto a=Clock::now();pool.parallel_for(b.lists.size(),[&](size_t id){const auto&v=b.lists[id];if(v.empty())return;int tx=id%b.cols,ty=id/b.cols,x0=tx*b.tile,y0=ty*b.tile;for(uint32_t i:v)paint(s[i],f,x0,y0,std::min(f.w,x0+b.tile),std::min(f.h,y0+b.tile));});return std::chrono::duration<double,std::milli>(Clock::now()-a).count();
}
static void tile_per_frame(const std::vector<Primitive>&s,Frame&f,const Bins&b,unsigned workers){
 std::atomic<size_t>next{0};unsigned n=std::max(1u,std::min(workers,static_cast<unsigned>(b.lists.size())));std::vector<std::thread>ts;
 for(unsigned k=0;k<n;++k)ts.emplace_back([&]{for(;;){size_t id=next.fetch_add(1);if(id>=b.lists.size())break;const auto&v=b.lists[id];if(v.empty())continue;int tx=id%b.cols,ty=id/b.cols,x0=tx*b.tile,y0=ty*b.tile;for(uint32_t i:v)paint(s[i],f,x0,y0,std::min(f.w,x0+b.tile),std::min(f.h,y0+b.tile));}});
 for(auto&t:ts)t.join();
}
static void direct(const std::vector<Primitive>&s,Frame&f,unsigned n){n=std::max(1u,std::min(n,static_cast<unsigned>(f.h)));std::vector<std::thread>ts;for(unsigned i=0;i<n;++i){int y0=static_cast<uint64_t>(f.h)*i/n,y1=static_cast<uint64_t>(f.h)*(i+1)/n;ts.emplace_back([&,y0,y1]{for(auto&p:s)paint(p,f,0,y0,f.w,y1);});}for(auto&t:ts)t.join();}
static double med(std::vector<double>v);
static void reset_frame(Frame&f){std::fill(f.pixels.begin(),f.pixels.end(),0xff101820u);}
static void rebuild_bins(const std::vector<Primitive>&s,const Frame&f,Bins&b){
 for(auto&v:b.lists)v.clear();b.refs=0;b.nonempty=0;auto a=Clock::now();
 for(uint32_t i=0;i<s.size();++i){const auto&p=s[i];int l=std::max(0,p.x),t=std::max(0,p.y),r=std::min(f.w,p.x+p.w),z=std::min(f.h,p.y+p.h);if(l>=r||t>=z)continue;int x0=l/b.tile,y0=t/b.tile,x1=(r-1)/b.tile,y1=(z-1)/b.tile;for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x)b.lists[static_cast<size_t>(y)*b.cols+x].push_back(i);}
 b.build_ms=std::chrono::duration<double,std::milli>(Clock::now()-a).count();for(auto&v:b.lists){b.refs+=v.size();if(!v.empty())++b.nonempty;}
}
static uint64_t morton_code(unsigned x,unsigned y){uint64_t z=0;for(unsigned i=0;i<32;++i){z|=static_cast<uint64_t>((x>>i)&1u)<<(2*i);z|=static_cast<uint64_t>((y>>i)&1u)<<(2*i+1);}return z;}
static std::vector<size_t> tile_order(const Bins&b,bool morton){std::vector<size_t> ids(b.lists.size());for(size_t i=0;i<ids.size();++i)ids[i]=i;if(morton)std::stable_sort(ids.begin(),ids.end(),[&](size_t a,size_t c){return morton_code(a%b.cols,a/b.cols)<morton_code(c%b.cols,c/b.cols);});return ids;}
static double render_order(const std::vector<Primitive>&s,Frame&f,const Bins&b,const std::vector<size_t>&order,WorkerPool&pool){
 auto a=Clock::now();pool.parallel_for(order.size(),[&](size_t k){size_t id=order[k];const auto&v=b.lists[id];if(v.empty())return;int tx=id%b.cols,ty=id/b.cols,x0=tx*b.tile,y0=ty*b.tile;for(uint32_t i:v)paint(s[i],f,x0,y0,std::min(f.w,x0+b.tile),std::min(f.h,y0+b.tile));});return std::chrono::duration<double,std::milli>(Clock::now()-a).count();
}
static void run_reuse_case(int w,int h,int count,int profile,unsigned n,int tile,int reps,WorkerPool&pool){
 auto scene=make_scene(w,h,count,profile);Frame frame(w,h),reference(w,h);Bins bins;bins.tile=tile;bins.cols=(w+tile-1)/tile;bins.rows=(h+tile-1)/tile;bins.lists.resize(static_cast<size_t>(bins.cols)*bins.rows);
 rebuild_bins(scene,frame,bins);auto row=tile_order(bins,false),morton=tile_order(bins,true);
 std::vector<double> rebuild_ms,row_ms,morton_ms;
 for(int r=0;r<reps+1;++r){
  auto moving=scene;for(size_t i=0;i<moving.size();++i){if((i%4)==0){moving[i].x=(moving[i].x+13+r*7)%std::max(1,w-moving[i].w);moving[i].y=(moving[i].y+9+r*5)%std::max(1,h-moving[i].h);}}
  reset_frame(reference);direct(moving,reference,n);uint64_t check=reference.checksum();
  reset_frame(frame);auto a=Clock::now();rebuild_bins(moving,frame,bins);double rb=std::chrono::duration<double,std::milli>(Clock::now()-a).count();
  // The tile grid is fixed for this renderer instance. Reuse the precomputed
  // traversal orders across moving frames; only primitive-to-tile bins change.
  reset_frame(frame);double rt=render_order(moving,frame,bins,row,pool);if(frame.checksum()!=check)std::exit(13);
  reset_frame(frame);double mt=render_order(moving,frame,bins,morton,pool);if(frame.checksum()!=check)std::exit(14);
  if(r){rebuild_ms.push_back(rb);row_ms.push_back(rt);morton_ms.push_back(mt);}
 }
 std::cout<<"REUSE,"<<w<<"x"<<h<<","<<count<<","<<profile<<","<<n<<","<<tile<<","<<std::fixed<<std::setprecision(3)<<med(rebuild_ms)<<","<<med(row_ms)<<","<<med(morton_ms)<<","<<med(rebuild_ms)+med(row_ms)<<","<<med(rebuild_ms)+med(morton_ms)<<","<<bins.nonempty<<","<<bins.refs<<"\n";
}
static double med(std::vector<double>v){std::sort(v.begin(),v.end());return v[v.size()/2];}
static void run_case(int w,int h,int count,int profile,unsigned n,int tile,int reps,WorkerPool&pool,double startup){
 auto s=make_scene(w,h,count,profile);Frame ref(w,h);direct(s,ref,n);uint64_t expected=ref.checksum();Bins bins=build_bins(s,ref,tile);
 std::vector<double> direct_ms,spawn_ms,pool_ms,build_ms,pool_total;size_t frames=reps+1;
 for(size_t r=0;r<frames;++r){Frame d(w,h);auto a=Clock::now();direct(s,d,n);double dt=std::chrono::duration<double,std::milli>(Clock::now()-a).count();if(d.checksum()!=expected)std::exit(10);
  Frame spawned(w,h);a=Clock::now();tile_per_frame(s,spawned,bins,n);double st=std::chrono::duration<double,std::milli>(Clock::now()-a).count();if(spawned.checksum()!=expected)std::exit(11);
  Frame reused(w,h);double pt=render_pool(s,reused,bins,pool);if(reused.checksum()!=expected)std::exit(12);
  if(r){direct_ms.push_back(dt);spawn_ms.push_back(st);pool_ms.push_back(pt);build_ms.push_back(bins.build_ms);pool_total.push_back(pt+bins.build_ms);}
 }
 double d=med(direct_ms),sp=med(spawn_ms),p=med(pool_ms),bt=med(pool_total);
 std::cout<<w<<"x"<<h<<","<<count<<","<<profile<<","<<n<<","<<tile<<","<<std::fixed<<std::setprecision(3)<<d<<","<<med(spawn_ms)<<","<<p<<","<<med(build_ms)<<","<<bt<<","<<d/bt<<","<<startup<<","<<bins.nonempty<<","<<bins.refs<<","<<std::hex<<std::setw(16)<<std::setfill('0')<<expected<<std::setfill(' ')<<std::dec<<"\n";
}
}
int main(int argc,char**argv){unsigned n=4;int reps=5;bool quick=false;for(int i=1;i<argc;++i){std::string a=argv[i];if(a=="--threads"&&i+1<argc)n=std::stoul(argv[++i]);else if(a=="--reps"&&i+1<argc)reps=std::max(3,std::stoi(argv[++i]));else if(a=="--quick")quick=true;else if(a=="--help"){std::cout<<"--threads N --reps N --quick\n";return 0;}else return 2;}
 auto start=mvf::Clock::now();mvf::WorkerPool pool(n);double startup=std::chrono::duration<double,std::milli>(mvf::Clock::now()-start).count();
 std::cout<<"resolution,primitives,profile,threads,tile_px,direct_mt_ms,threaded_tile_ms,pool_render_ms,bin_ms,pool_total_ms,direct_over_pool_total,pool_startup_ms,nonempty_tiles,primitive_tile_refs,checksum\n";
 const int sizes[]={64,128,256};const int widths[]={640,1280,1920,3840},heights[]={360,720,1080,2160},counts[]={500,1000,1800,3000};int lim=quick?1:4,profiles=quick?1:3;
 for(int r=0;r<lim;++r)for(int profile=0;profile<profiles;++profile)for(int tile:sizes)mvf::run_case(widths[r],heights[r],counts[r],profile,n,tile,reps,pool,startup);
 std::cout<<"mode,resolution,primitives,profile,threads,tile_px,bin_rebuild_ms,row_pool_ms,morton_pool_ms,row_total_ms,morton_total_ms,nonempty_tiles,primitive_tile_refs\n";
 for(int r=0;r<lim;++r)for(int profile=0;profile<profiles;++profile)for(int tile:sizes)mvf::run_reuse_case(widths[r],heights[r],counts[r],profile,n,tile,reps,pool);
}
