#include "matrixflow_kernel_registry.h"
#include <string.h>

static void add_scalar(const uint32_t *a,const uint32_t *b,uint32_t *out,size_t n) {
    for(size_t i=0;i<n;++i) out[i]=a[i]+b[i];
}
static void add_unrolled4(const uint32_t *a,const uint32_t *b,uint32_t *out,size_t n) {
    size_t i=0;
    for(;i+4<=n;i+=4) {
        out[i]=a[i]+b[i]; out[i+1]=a[i+1]+b[i+1];
        out[i+2]=a[i+2]+b[i+2]; out[i+3]=a[i+3]+b[i+3];
    }
    for(;i<n;++i) out[i]=a[i]+b[i];
}
static const mf_kernel_descriptor registry[] = {
    {"add-u32-scalar-v1","add_u32","portable",0,0,add_scalar},
    {"add-u32-unrolled4-x86-v1","add_u32","x86_64",0,1048576,add_unrolled4}
};
size_t mf_kernel_registry_count(void) { return sizeof(registry)/sizeof(registry[0]); }
const mf_kernel_descriptor *mf_kernel_registry_at(size_t i) {
    return i<mf_kernel_registry_count()?&registry[i]:0;
}
const mf_kernel_descriptor *mf_kernel_select(const char *op,const char *arch,
                                               uint64_t features,size_t n) {
    if(!op || !arch || strcmp(op,"add_u32")!=0) return 0;
    if(strcmp(arch,"x86_64")!=0 && strcmp(arch,"aarch64")!=0 &&
       strcmp(arch,"portable")!=0) return 0;
    const mf_kernel_descriptor *best=&registry[0];
    for(size_t i=0;i<mf_kernel_registry_count();++i) {
        const mf_kernel_descriptor *candidate=&registry[i];
        if((strcmp(candidate->architecture,"portable")!=0 &&
            strcmp(candidate->architecture,arch)!=0) ||
           (candidate->required_features & ~features)!=0 ||
           n<candidate->minimum_elements) continue;
        if(candidate->minimum_elements>=best->minimum_elements)
            best=candidate;
    }
    return best;
}
