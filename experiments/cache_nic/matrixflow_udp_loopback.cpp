#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <netinet/in.h>
#include <unistd.h>
#include <vector>
#include <thread>
#include <cerrno>

using Clock=std::chrono::steady_clock;
constexpr std::size_t PACKET=64, HEADER=16, SYMBOLS=16;
using Frame=std::array<std::uint8_t,PACKET>;

static std::uint8_t transform(std::uint8_t x) { return static_cast<std::uint8_t>((x*x+3*x+5)&15); }
static Frame make_frame(std::uint32_t seq) {
    Frame f{};
    f[0]='M'; f[1]='F'; f[2]='N'; f[3]='1';
    f[4]=static_cast<std::uint8_t>(seq>>24); f[5]=static_cast<std::uint8_t>(seq>>16);
    f[6]=static_cast<std::uint8_t>(seq>>8); f[7]=static_cast<std::uint8_t>(seq);
    for(std::size_t i=0;i<SYMBOLS;++i) f[HEADER+i]=static_cast<std::uint8_t>((seq*13+i*7+(seq>>3))&15);
    return f;
}
static bool process(Frame& f) {
    if(f[0]!='M'||f[1]!='F'||f[2]!='N'||f[3]!='1') return false;
    for(std::size_t i=0;i<SYMBOLS;++i) f[HEADER+i]=transform(f[HEADER+i]);
    return true;
}
static std::uint32_t sequence(const Frame& f) {
    return (std::uint32_t(f[4])<<24)|(std::uint32_t(f[5])<<16)|(std::uint32_t(f[6])<<8)|f[7];
}
static double percentile(std::vector<double> v,double p) {
    std::sort(v.begin(),v.end());
    return v[std::min(v.size()-1,static_cast<std::size_t>((v.size()-1)*p))];
}
static void require(bool ok,const char* msg) { if(!ok) { std::cerr<<msg<<" errno="<<errno<<"\n"; std::exit(1); } }

int main(int argc,char** argv) {
    const int count=argc>1?std::stoi(argv[1]):2000;
    require(count>=64,"packet count must be >=64");
    int server=socket(AF_INET,SOCK_DGRAM,0), client=socket(AF_INET,SOCK_DGRAM,0);
    require(server>=0&&client>=0,"socket failed");
    int buf=4*1024*1024;
    setsockopt(server,SOL_SOCKET,SO_RCVBUF,&buf,sizeof(buf));
    setsockopt(client,SOL_SOCKET,SO_RCVBUF,&buf,sizeof(buf));
    timeval tv{2,0}; setsockopt(client,SOL_SOCKET,SO_RCVTIMEO,&tv,sizeof(tv));
    sockaddr_in addr{}; addr.sin_family=AF_INET; addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK); addr.sin_port=0;
    require(bind(server,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))==0,"bind failed");
    socklen_t alen=sizeof(addr); require(getsockname(server,reinterpret_cast<sockaddr*>(&addr),&alen)==0,"getsockname failed");
    std::atomic<bool> stop{false}; std::atomic<std::uint64_t> echoed{0},bad{0};
    std::thread worker([&]{
        pollfd pfd{server,POLLIN,0};
        while(!stop.load()) {
            int ready=poll(&pfd,1,100);
            if(ready<=0) continue;
            Frame f{}; sockaddr_in peer{}; socklen_t plen=sizeof(peer);
            auto n=recvfrom(server,f.data(),f.size(),0,reinterpret_cast<sockaddr*>(&peer),&plen);
            if(n!=static_cast<ssize_t>(PACKET)||!process(f)) { ++bad; continue; }
            if(sendto(server,f.data(),f.size(),0,reinterpret_cast<sockaddr*>(&peer),plen)==static_cast<ssize_t>(PACKET)) ++echoed;
        }
    });

    std::cout<<std::fixed<<std::setprecision(2);
    bool all_ok=true;
    for(int batch:{1,8,16,32,64}) {
        std::vector<std::uint64_t> sent_at(count);
        std::vector<double> latencies; latencies.reserve(count);
        int sent=0,received=0;
        auto start=Clock::now();
        while(received<count) {
            int window=std::min(batch,count-sent);
            for(int k=0;k<window;++k) {
                auto f=make_frame(static_cast<std::uint32_t>(sent));
                sent_at[sent]=static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());
                auto n=sendto(client,f.data(),f.size(),0,reinterpret_cast<sockaddr*>(&addr),sizeof(addr));
                require(n==static_cast<ssize_t>(PACKET),"sendto failed");
                ++sent;
            }
            for(int k=0;k<window;++k) {
                Frame f{}; auto n=recvfrom(client,f.data(),f.size(),0,nullptr,nullptr);
                require(n==static_cast<ssize_t>(PACKET),"recvfrom timeout/failure");
                auto seq=sequence(f); require(seq<static_cast<std::uint32_t>(sent),"invalid sequence");
                auto expected=make_frame(seq); process(expected);
                require(f==expected,"payload mismatch");
                auto now=static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());
                latencies.push_back(static_cast<double>(now-sent_at[seq])/1000.0);
                ++received;
            }
        }
        double elapsed=std::chrono::duration<double>(Clock::now()-start).count();
        auto med=percentile(latencies,0.50),p95=percentile(latencies,0.95),p99=percentile(latencies,0.99);
        std::cout<<"CXX_UDP batch="<<batch<<" packets="<<received<<" loss="<<(sent-received)
                 <<" median_rtt_us="<<med<<" p95_rtt_us="<<p95<<" p99_rtt_us="<<p99
                 <<" packets_per_second="<<(received/elapsed)<<"\n";
        if(sent!=received) all_ok=false;
    }
    stop=true; worker.join(); close(server); close(client);
    std::cout<<"CXX_UDP_SERVER echoed="<<echoed<<" bad="<<bad<<"\n";
    if(!all_ok||bad||echoed!=static_cast<std::uint64_t>(count)*5) return 1;
    std::cout<<"MATRIXFLOW_CXX_UDP_LOOPBACK_PASS\n";
    return 0;
}
