// Compare one-frame writes with grouped framed TCP loopback writes.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>
using Clock=std::chrono::steady_clock;
static constexpr uint32_t MAGIC=0x4d464355, FRAMES=256;
static constexpr size_t PAYLOAD=32*1024;
#pragma pack(push,1)
struct Header{uint32_t magic,sequence,length,checksum;};
#pragma pack(pop)
static uint32_t hash32(const uint8_t*p,size_t n){uint32_t h=2166136261u;for(size_t i=0;i<n;++i)h=(h^p[i])*16777619u;return h;}
static bool send_all(int fd,const uint8_t*p,size_t n){while(n){ssize_t k=send(fd,p,n,0);if(k<=0)return false;p+=k;n-=size_t(k);}return true;}
static bool recv_all(int fd,uint8_t*p,size_t n){while(n){ssize_t k=recv(fd,p,n,MSG_WAITALL);if(k<=0)return false;p+=k;n-=size_t(k);}return true;}
static bool run_case(uint32_t group){
 int listener=socket(AF_INET,SOCK_STREAM,0);if(listener<0)return false;
 int yes=1;setsockopt(listener,SOL_SOCKET,SO_REUSEADDR,&yes,sizeof(yes));
 sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);addr.sin_port=0;
 if(bind(listener,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))<0||listen(listener,1)<0)return false;
 socklen_t alen=sizeof(addr);getsockname(listener,reinterpret_cast<sockaddr*>(&addr),&alen);
 bool server_ok=false;
 std::thread server([&]{int fd=accept(listener,nullptr,nullptr);if(fd<0)return;std::vector<uint8_t> p(PAYLOAD);
   server_ok=true;for(uint32_t i=0;i<FRAMES;++i){Header h{};
     if(!recv_all(fd,reinterpret_cast<uint8_t*>(&h),sizeof(h))||h.magic!=MAGIC||h.sequence!=i||h.length!=PAYLOAD||
        !recv_all(fd,p.data(),p.size())||hash32(p.data(),p.size())!=h.checksum){server_ok=false;break;}}
   close(fd);});
 int fd=socket(AF_INET,SOCK_STREAM,0);if(fd<0||connect(fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))<0)return false;
 std::vector<uint8_t> payload(PAYLOAD);for(size_t i=0;i<PAYLOAD;++i)payload[i]=uint8_t((i*31u+7u)&255u);
 const uint32_t sum=hash32(payload.data(),payload.size());
 std::vector<uint8_t> batch((sizeof(Header)+PAYLOAD)*group);
 auto t0=Clock::now();
 for(uint32_t base=0;base<FRAMES;base+=group){size_t off=0;uint32_t count=std::min(group,FRAMES-base);
   for(uint32_t j=0;j<count;++j){Header h{MAGIC,base+j,uint32_t(PAYLOAD),sum};
     if(group==1){if(!send_all(fd,reinterpret_cast<uint8_t*>(&h),sizeof(h))||!send_all(fd,payload.data(),payload.size()))return false;}
     else{std::memcpy(batch.data()+off,&h,sizeof(h));off+=sizeof(h);std::memcpy(batch.data()+off,payload.data(),PAYLOAD);off+=PAYLOAD;}}
   if(group>1&&!send_all(fd,batch.data(),off))return false;
 }
 shutdown(fd,SHUT_WR);close(fd);server.join();close(listener);
 double sec=std::chrono::duration<double>(Clock::now()-t0).count();
 uint64_t bytes=uint64_t(FRAMES)*PAYLOAD;
 std::cout<<"group="<<group<<" frames="<<FRAMES<<" payload_bytes="<<bytes
          <<" integrity="<<(server_ok?"PASS":"FAIL")<<" seconds="<<sec
          <<" payload_MB_s="<<(bytes/1e6/sec)<<"\n";
 return server_ok;
}
int main(){bool a=run_case(1);bool b=run_case(16);return a&&b?0:1;}
