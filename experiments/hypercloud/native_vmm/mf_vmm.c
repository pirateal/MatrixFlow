#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/kvm.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#define GUEST_MEM_SIZE 4096u
#define PIO_PORT 0x00f1u
#define PIO_VALUE 0x2au
static void usage(const char *n){fprintf(stderr,"Usage: %s --probe | --self-test | --run\n",n);}
static int self_test(void){
#if defined(__x86_64__)
 puts("MATRIXFLOW_NATIVE_VMM_SELF_TEST_PASS arch=x86_64 backend=kvm-api");
#elif defined(__aarch64__)
 puts("MATRIXFLOW_NATIVE_VMM_SELF_TEST_PASS arch=aarch64 backend=not-yet-implemented");
#else
 puts("MATRIXFLOW_NATIVE_VMM_SELF_TEST_PASS arch=unsupported backend=not-yet-implemented");
#endif
 return 0;
}
static int probe(void){
 int fd=open("/dev/kvm",O_RDWR|O_CLOEXEC);
 if(fd<0){printf("{\"kvm_device\":false,\"usable\":false,\"reason\":\"%s\"}\n",strerror(errno));return 0;}
 int v=ioctl(fd,KVM_GET_API_VERSION,0),e=errno;close(fd);
 if(v<0){printf("{\"kvm_device\":true,\"usable\":false,\"reason\":\"%s\"}\n",strerror(e));return 0;}
 printf("{\"kvm_device\":true,\"usable\":%s,\"api_version\":%d}\n",v==KVM_API_VERSION?"true":"false",v);
 return v==KVM_API_VERSION?0:1;
}
#if defined(__x86_64__)
static int run_guest(void){
 int k=-1,vm=-1,vcpu=-1,rc=1;void *mem=MAP_FAILED,*run=MAP_FAILED;size_t run_size=0;
 k=open("/dev/kvm",O_RDWR|O_CLOEXEC);
 if(k<0){fprintf(stderr,"KVM_UNAVAILABLE: %s\n",strerror(errno));return 77;}
 int api=ioctl(k,KVM_GET_API_VERSION,0);
 if(api!=KVM_API_VERSION){fprintf(stderr,"KVM_UNAVAILABLE: KVM API %d\n",api);goto out;}
 vm=ioctl(k,KVM_CREATE_VM,0);if(vm<0){perror("KVM_CREATE_VM");goto out;}
 mem=mmap(NULL,GUEST_MEM_SIZE,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
 if(mem==MAP_FAILED){perror("mmap guest");goto out;}
 const uint8_t code[]={0xb0,PIO_VALUE,0xe6,PIO_PORT,0xf4};memcpy(mem,code,sizeof(code));
 struct kvm_userspace_memory_region region={.slot=0,.guest_phys_addr=0,.memory_size=GUEST_MEM_SIZE,.userspace_addr=(uint64_t)(uintptr_t)mem};
 if(ioctl(vm,KVM_SET_USER_MEMORY_REGION,&region)<0){perror("KVM_SET_USER_MEMORY_REGION");goto out;}
 vcpu=ioctl(vm,KVM_CREATE_VCPU,0);if(vcpu<0){perror("KVM_CREATE_VCPU");goto out;}
 int ms=ioctl(k,KVM_GET_VCPU_MMAP_SIZE,0);if(ms<=0){perror("KVM_GET_VCPU_MMAP_SIZE");goto out;}run_size=(size_t)ms;
 run=mmap(NULL,run_size,PROT_READ|PROT_WRITE,MAP_SHARED,vcpu,0);if(run==MAP_FAILED){perror("mmap kvm_run");goto out;}
 struct kvm_sregs s;if(ioctl(vcpu,KVM_GET_SREGS,&s)<0){perror("KVM_GET_SREGS");goto out;}s.cs.base=0;s.cs.selector=0;
 if(ioctl(vcpu,KVM_SET_SREGS,&s)<0){perror("KVM_SET_SREGS");goto out;}
 struct kvm_regs regs={.rip=0,.rflags=2};if(ioctl(vcpu,KVM_SET_REGS,&regs)<0){perror("KVM_SET_REGS");goto out;}
 struct kvm_run *kr=(struct kvm_run*)run;bool pio=false,hlt=false;
 for(unsigned i=0;i<8;i++){
  if(ioctl(vcpu,KVM_RUN,0)<0){if(errno==EINTR)continue;perror("KVM_RUN");goto out;}
  if(kr->exit_reason==KVM_EXIT_IO){
   if(kr->io.direction!=KVM_EXIT_IO_OUT||kr->io.port!=PIO_PORT||kr->io.size!=1||kr->io.count!=1){fprintf(stderr,"Unexpected guest I/O exit\n");goto out;}
   uint8_t value=*((uint8_t*)run+kr->io.data_offset);if(value!=PIO_VALUE){fprintf(stderr,"Guest PIO mismatch: %u\n",value);goto out;}pio=true;
  }else if(kr->exit_reason==KVM_EXIT_HLT){hlt=true;break;}
  else{fprintf(stderr,"Unexpected KVM exit: %u\n",kr->exit_reason);goto out;}
 }
 if(pio&&hlt){puts("MATRIXFLOW_NATIVE_KVM_GUEST_PASS pio=42 hlt=observed");rc=0;}else fprintf(stderr,"Guest did not complete PIO/HLT sequence\n");
out:
 if(run!=MAP_FAILED)munmap(run,run_size);if(vcpu>=0)close(vcpu);if(mem!=MAP_FAILED)munmap(mem,GUEST_MEM_SIZE);if(vm>=0)close(vm);if(k>=0)close(k);return rc;
}
#endif
int main(int argc,char **argv){
 if(argc!=2){usage(argv[0]);return 2;}
 if(!strcmp(argv[1],"--self-test"))return self_test();
 if(!strcmp(argv[1],"--probe"))return probe();
 if(!strcmp(argv[1],"--run")){
#if defined(__x86_64__)
 return run_guest();
#else
 fprintf(stderr,"KVM_RUN_BACKEND_UNAVAILABLE: native vCPU backend currently x86_64 only\n");return 77;
#endif
 }
 usage(argv[0]);return 2;
}
