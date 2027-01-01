#include "matrixflow_kernel_registry.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
int main(void) {
    uint32_t a[513],b[513],ref[513],out[513];
    for(size_t i=0;i<513;++i){a[i]=(uint32_t)(i*2654435761u);b[i]=(uint32_t)(i*17u+9u);ref[i]=a[i]+b[i];}
    const mf_kernel_descriptor *small=mf_kernel_select("add_u32","x86_64",0,17);
    const mf_kernel_descriptor *large=mf_kernel_select("add_u32","x86_64",0,2097152);
    const mf_kernel_descriptor *arm_large=mf_kernel_select("add_u32","aarch64",0,2097152);
    const mf_kernel_descriptor *unrolled=mf_kernel_registry_at(1);
    if(!small||!large||!arm_large||!unrolled||
       strcmp(small->kernel_id,"add-u32-scalar-v1")||
       strcmp(large->kernel_id,"add-u32-unrolled4-x86-v1")||
       strcmp(arm_large->kernel_id,"add-u32-scalar-v1")) return 1;
    small->run(a,b,out,17);
    if(memcmp(out,ref,17*sizeof(uint32_t))) return 2;
    unrolled->run(a,b,out,513);
    if(memcmp(out,ref,sizeof(ref))) return 3;
    if(mf_kernel_select("unknown","portable",0,999)!=0) return 4;
    if(mf_kernel_select("add_u32","mystery",0,999)!=0) return 5;
    if(mf_kernel_registry_count()!=2||mf_kernel_registry_at(2)!=0) return 6;
    puts("{\"schema\":\"matrixflow-kernel-registry-test-v1\",\"x86_large\":\"add-u32-unrolled4-x86-v1\",\"arm_large\":\"add-u32-scalar-v1\",\"elements\":2097152,\"correct\":true}");
    return 0;
}
