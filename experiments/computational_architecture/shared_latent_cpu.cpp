// MatrixFlow: fused shared-latent multi-output CPU projection.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using Vec=std::vector<float>;
using Clock=std::chrono::steady_clock;

struct Shape { int batch, heads, outputs, inputs, rank; };

static void dense_heads(const Vec& w,const Vec& x,Vec& y,const Shape& s) {
    std::fill(y.begin(),y.end(),0.0f);
    for(int b=0;b<s.batch;++b)
      for(int h=0;h<s.heads;++h)
        for(int o=0;o<s.outputs;++o) {
          float sum=0.0f;
          const std::size_t wr=(static_cast<std::size_t>(h)*s.outputs+o)*s.inputs;
          const std::size_t xr=static_cast<std::size_t>(b)*s.inputs;
          for(int i=0;i<s.inputs;++i) sum += w[wr+i]*x[xr+i];
          y[(static_cast<std::size_t>(b)*s.heads+h)*s.outputs+o]=sum;
        }
}

static void shared_latent(const Vec& a,const Vec& basis,const Vec& x,Vec& z,Vec& y,const Shape& s) {
    std::fill(z.begin(),z.end(),0.0f);
    std::fill(y.begin(),y.end(),0.0f);
    // Project each input into the shared latent basis once per batch item.
    for(int b=0;b<s.batch;++b)
      for(int r=0;r<s.rank;++r) {
        float sum=0.0f;
        const std::size_t br=static_cast<std::size_t>(r)*s.inputs;
        const std::size_t xr=static_cast<std::size_t>(b)*s.inputs;
        for(int i=0;i<s.inputs;++i) sum += basis[br+i]*x[xr+i];
        z[static_cast<std::size_t>(b)*s.rank+r]=sum;
      }
    // Fan the same latent vector out to all heads.
    for(int b=0;b<s.batch;++b)
      for(int h=0;h<s.heads;++h)
        for(int o=0;o<s.outputs;++o) {
          float sum=0.0f;
          const std::size_t ar=(static_cast<std::size_t>(h)*s.outputs+o)*s.rank;
          const std::size_t zr=static_cast<std::size_t>(b)*s.rank;
          for(int r=0;r<s.rank;++r) sum += a[ar+r]*z[zr+r];
          y[(static_cast<std::size_t>(b)*s.heads+h)*s.outputs+o]=sum;
        }
}

static double median(std::vector<double> v) {
    std::sort(v.begin(),v.end()); return v[v.size()/2];
}
template<class Fn>
static double measure(Fn fn,int reps) {
    fn(); // warm-up
    std::vector<double> samples;
    for(int r=0;r<reps;++r) {
        const auto t0=Clock::now(); fn(); const auto t1=Clock::now();
        samples.push_back(std::chrono::duration<double,std::milli>(t1-t0).count());
    }
    return median(samples);
}
static float max_error(const Vec& a,const Vec& b) {
    float e=0.0f;
    for(std::size_t i=0;i<a.size();++i) e=std::max(e,std::fabs(a[i]-b[i]));
    return e;
}

int main(int argc,char** argv) {
    Shape s{16,8,128,256,16}; int reps=9; bool smoke=false;
    for(int i=1;i<argc;++i) {
        const std::string arg=argv[i];
        if(arg=="--smoke") smoke=true;
        else if(arg=="--repeats" && i+1<argc) reps=std::atoi(argv[++i]);
        else if(arg=="--batch" && i+1<argc) s.batch=std::atoi(argv[++i]);
        else if(arg=="--heads" && i+1<argc) s.heads=std::atoi(argv[++i]);
        else if(arg=="--outputs" && i+1<argc) s.outputs=std::atoi(argv[++i]);
        else if(arg=="--inputs" && i+1<argc) s.inputs=std::atoi(argv[++i]);
        else if(arg=="--rank" && i+1<argc) s.rank=std::atoi(argv[++i]);
    }
    if(smoke) { s={2,4,16,32,4}; reps=3; }
    if(reps<=0 || s.batch<=0 || s.heads<=0 || s.outputs<=0 || s.inputs<=0 || s.rank<=0 || s.rank>s.inputs) return 2;
    const std::size_t wc=static_cast<std::size_t>(s.heads)*s.outputs*s.inputs;
    const std::size_t ac=static_cast<std::size_t>(s.heads)*s.outputs*s.rank;
    const std::size_t xc=static_cast<std::size_t>(s.batch)*s.inputs;
    Vec basis(static_cast<std::size_t>(s.rank)*s.inputs),a(ac),x(xc),w(wc);
    Vec yd(static_cast<std::size_t>(s.batch)*s.heads*s.outputs),yf(yd.size());
    Vec z(static_cast<std::size_t>(s.batch)*s.rank);
    uint32_t seed=987654321;
    auto rnd=[&seed](){seed=seed*1664525u+1013904223u;return (static_cast<float>((seed>>8)&0xffff)/32768.0f)-1.0f;};
    for(float& v:basis) v=rnd();
    for(float& v:a) v=rnd();
    for(float& v:x) v=rnd();
    // Materialise W before timing: dense baseline does not pay setup cost inside its timed path.
    for(int h=0;h<s.heads;++h)
      for(int o=0;o<s.outputs;++o)
        for(int i=0;i<s.inputs;++i) {
          float sum=0.0f;
          for(int r=0;r<s.rank;++r)
            sum += a[(static_cast<std::size_t>(h)*s.outputs+o)*s.rank+r]*basis[static_cast<std::size_t>(r)*s.inputs+i];
          w[(static_cast<std::size_t>(h)*s.outputs+o)*s.inputs+i]=sum;
        }
    dense_heads(w,x,yd,s);
    shared_latent(a,basis,x,z,yf,s);
    const float err=max_error(yd,yf);
    const double dense_ms=measure([&](){dense_heads(w,x,yd,s);},reps);
    const double factor_ms=measure([&](){shared_latent(a,basis,x,z,yf,s);},reps);
    const double dense_macs=static_cast<double>(s.batch)*s.heads*s.outputs*s.inputs;
    const double factor_macs=static_cast<double>(s.batch)*(s.rank*s.inputs+s.heads*s.outputs*s.rank);
    const std::size_t dense_bytes=wc*sizeof(float);
    const std::size_t factor_bytes=(ac+basis.size())*sizeof(float);
    std::cout<<std::fixed<<std::setprecision(7)
      <<"{\"batch\":"<<s.batch<<",\"heads\":"<<s.heads<<",\"outputs_per_head\":"<<s.outputs
      <<",\"inputs\":"<<s.inputs<<",\"rank\":"<<s.rank
      <<",\"max_abs_error\":"<<err<<",\"dense_macs\":"<<dense_macs
      <<",\"shared_latent_macs\":"<<factor_macs
      <<",\"mac_reduction\":"<<(dense_macs/factor_macs)
      <<",\"dense_weight_bytes\":"<<dense_bytes
      <<",\"factor_bytes\":"<<factor_bytes
      <<",\"weight_storage_reduction\":"<<(static_cast<double>(dense_bytes)/factor_bytes)
      <<",\"dense_ms\":"<<dense_ms<<",\"shared_latent_ms\":"<<factor_ms
      <<",\"measured_speedup\":"<<(dense_ms/factor_ms)<<"}\n";
}
