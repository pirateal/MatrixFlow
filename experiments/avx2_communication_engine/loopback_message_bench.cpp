// Loopback transport benchmark: framed messages, grouped writes, exact payload validation.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
static constexpr uint32_t MAGIC = 0x4d464355;
static constexpr size_t PAYLOAD = 32 * 1024;
static constexpr uint32_t FRAMES = 256;
static constexpr uint32_t GROUP = 16;
#pragma pack(push, 1)
struct Header { uint32_t magic, sequence, length, checksum; };
#pragma pack(pop)
static uint32_t hash32(const uint8_t* p, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i=0;i<n;++i) h = (h ^ p[i]) * 16777619u;
    return h;
}
static bool send_all(int fd, const uint8_t* p, size_t n) {
    while (n) { ssize_t k=send(fd,p,n,0); if(k<=0)return false; p+=k; n-=static_cast<size_t>(k); }
    return true;
}
static bool recv_all(int fd, uint8_t* p, size_t n) {
    while (n) { ssize_t k=recv(fd,p,n,MSG_WAITALL); if(k<=0)return false; p+=k; n-=static_cast<size_t>(k); }
    return true;
}
int main() {
    int listener=socket(AF_INET,SOCK_STREAM,0);
    if(listener<0){perror("socket");return 1;}
    int yes=1; setsockopt(listener,SOL_SOCKET,SO_REUSEADDR,&yes,sizeof(yes));
    sockaddr_in addr{}; addr.sin_family=AF_INET; addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK); addr.sin_port=0;
    if(bind(listener,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))<0 || listen(listener,1)<0){perror("bind/listen");return 2;}
    socklen_t alen=sizeof(addr); getsockname(listener,reinterpret_cast<sockaddr*>(&addr),&alen);
    bool server_ok=false;
    std::thread server([&]{
        int fd=accept(listener,nullptr,nullptr); if(fd<0)return;
        std::vector<uint8_t> payload(PAYLOAD);
        server_ok=true;
        for(uint32_t i=0;i<FRAMES;++i){
            Header h{};
            if(!recv_all(fd,reinterpret_cast<uint8_t*>(&h),sizeof(h))){server_ok=false;break;}
            if(h.magic!=MAGIC || h.sequence!=i || h.length!=PAYLOAD ||
               !recv_all(fd,payload.data(),payload.size()) || hash32(payload.data(),payload.size())!=h.checksum){server_ok=false;break;}
        }
        close(fd);
    });
    int client=socket(AF_INET,SOCK_STREAM,0);
    if(client<0 || connect(client,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))<0){perror("connect");return 3;}
    std::vector<uint8_t> payload(PAYLOAD);
    for(size_t i=0;i<PAYLOAD;++i) payload[i]=static_cast<uint8_t>((i*31u+7u)&255u);
    std::vector<uint8_t> batch((sizeof(Header)+PAYLOAD)*GROUP);
    auto t0=Clock::now();
    for(uint32_t base=0;base<FRAMES;base+=GROUP){
        size_t off=0;
        for(uint32_t j=0;j<GROUP;++j){
            Header h{MAGIC,base+j,static_cast<uint32_t>(PAYLOAD),hash32(payload.data(),payload.size())};
            std::memcpy(batch.data()+off,&h,sizeof(h)); off+=sizeof(h);
            std::memcpy(batch.data()+off,payload.data(),payload.size()); off+=PAYLOAD;
        }
        if(!send_all(client,batch.data(),off)){perror("send");return 4;}
    }
    shutdown(client,SHUT_WR); close(client); server.join(); close(listener);
    auto t1=Clock::now();
    double sec=std::chrono::duration<double>(t1-t0).count();
    const uint64_t bytes=uint64_t(FRAMES)*PAYLOAD;
    std::cout<<"tcp_loopback_frames="<<FRAMES<<" payload_bytes="<<bytes
             <<" grouped_frames="<<GROUP<<" integrity="<<(server_ok?"PASS":"FAIL")
             <<" seconds="<<sec<<" payload_MB_s="<<(bytes/1e6/sec)<<"\n";
    return server_ok?0:5;
}
