// Independent-process TCP loopback: plain bulk buffer vs framed writes.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
using Clock=std::chrono::steady_clock;
static constexpr uint32_t MAGIC=0x4d465032, FRAMES=256;
static constexpr size_t PAYLOAD=32*1024;
#pragma pack(push,1)
struct Header{uint32_t magic,sequence,length,checksum;};
struct BulkHeader{uint32_t magic,length,checksum;};
#pragma pack(pop)
static uint32_t hash32(const uint8_t*p,size_t n){uint32_t h=2166136261u;for(size_t i=0;i<n;++i)h=(h^p[i])*16777619u;return h;}
static bool send_all(int fd,const uint8_t*p,size_t n){while(n){ssize_t k=send(fd,p,n,0);if(k<=0)return false;p+=k;n-=size_t(k);}return true;}
static bool recv_all(int fd,uint8_t*p,size_t n){while(n){ssize_t k=recv(fd,p,n,MSG_WAITALL);if(k<=0)return false;p+=k;n-=size_t(k);}return true;}
static int server_run(int listener,int mode){
 int fd=accept(listener,nullptr,nullptr);if(fd<0)return 2;
 const size_t total=size_t(FRAMES)*PAYLOAD;std::vector<uint8_t> data(mode==2?total:PAYLOAD);
 bool ok=true;
 if(mode==2){BulkHeader h{};ok=recv_all(fd,reinterpret_cast<uint8_t*>(&h),sizeof(h))&&h.magic==MAGIC&&h.length==total&&recv_all(fd,data.data(),total)&&hash32(data.data(),total)==h.checksum;}
 else {for(uint32_t i=0;i<FRAMES&&ok;++i){Header h{};ok=recv_all(fd,reinterpret_cast<uint8_t*>(&h),sizeof(h))&&h.magic==MAGIC&&h.sequence==i&&h.length==PAYLOAD&&recv_all(fd,data.data(),PAYLOAD)&&hash32(data.data(),PAYLOAD)==h.checksum;}}
 close(fd);return ok?0:3;
}
static bool run_case(const char*name,int mode,uint32_t group){
 int listener=socket(AF_INET,SOCK_STREAM,0);if(listener<0)return false;
 int yes=1;setsockopt(listener,SOL_SOCKET,SO_REUSEADDR,&yes,sizeof(yes));
 sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);addr.sin_port=0;
 if(bind(listener,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))<0||listen(listener,1)<0){close(listener);return false;}
 socklen_t alen=sizeof(addr);if(getsockname(listener,reinterpret_cast<sockaddr*>(&addr),&alen)<0){close(listener);return false;}
 pid_t child=fork();if(child<0){close(listener);return false;}
 if(child==0){int rc=server_run(listener,mode);close(listener);_exit(rc);}
 int fd=socket(AF_INET,SOCK_STREAM,0);
 if(fd<0||connect(fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))<0){if(fd>=0)close(fd);kill(child,SIGTERM);waitpid(child,nullptr,0);close(listener);return false;}
 const size_t total=size_t(FRAMES)*PAYLOAD;
 std::vector<uint8_t> payload(total);for(size_t i=0;i<total;++i)payload[i]=uint8_t((i*31u+7u)&255u);
 auto t0=Clock::now();
 if(mode==2){BulkHeader h{MAGIC,uint32_t(total),hash32(payload.data(),payload.size())};if(!send_all(fd,reinterpret_cast<uint8_t*>(&h),sizeof(h))||!send_all(fd,payload.data(),payload.size()))return false;}
 else {const uint32_t sum=hash32(payload.data(),PAYLOAD);std::vector<uint8_t> batch((sizeof(Header)+PAYLOAD)*group);
   for(uint32_t base=0;base<FRAMES;base+=group){size_t off=0;uint32_t count=std::min(group,FRAMES-base);
     for(uint32_t j=0;j<count;++j){Header h{MAGIC,base+j,uint32_t(PAYLOAD),sum};
       if(group==1){if(!send_all(fd,reinterpret_cast<uint8_t*>(&h),sizeof(h))||!send_all(fd,payload.data()+size_t(base+j)*PAYLOAD,PAYLOAD))return false;}
       else{std::memcpy(batch.data()+off,&h,sizeof(h));off+=sizeof(h);std::memcpy(batch.data()+off,payload.data()+size_t(base+j)*PAYLOAD,PAYLOAD);off+=PAYLOAD;}}
     if(group>1&&!send_all(fd,batch.data(),off))return false;
   }}
 shutdown(fd,SHUT_WR);close(fd);int status=0;waitpid(child,&status,0);close(listener);
 double sec=std::chrono::duration<double>(Clock::now()-t0).count();
 bool ok=WIFEXITED(status)&&WEXITSTATUS(status)==0;
 std::cout<<"mode="<<name<<" processes=2 payload_bytes="<<total<<" integrity="<<(ok?"PASS":"FAIL")
          <<" seconds="<<sec<<" payload_MB_s="<<(total/1e6/sec)<<"\n";
 return ok;
}
int main(){bool a=run_case("framed_single",0,1);bool b=run_case("framed_group16",1,16);bool c=run_case("plain_bulk",2,1);return a&&b&&c?0:1;}
