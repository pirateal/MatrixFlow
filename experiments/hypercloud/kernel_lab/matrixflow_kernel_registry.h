#ifndef MATRIXFLOW_KERNEL_REGISTRY_H
#define MATRIXFLOW_KERNEL_REGISTRY_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*mf_add_u32_fn)(const uint32_t *, const uint32_t *, uint32_t *, size_t);
typedef struct {
    const char *kernel_id;
    const char *operation;
    const char *architecture;
    uint64_t required_features;
    size_t minimum_elements;
    mf_add_u32_fn run;
} mf_kernel_descriptor;

/* Returns only built-in, statically linked implementations. */
const mf_kernel_descriptor *mf_kernel_select(const char *operation,
                                               const char *architecture,
                                               uint64_t available_features,
                                               size_t elements);
size_t mf_kernel_registry_count(void);
const mf_kernel_descriptor *mf_kernel_registry_at(size_t index);

#ifdef __cplusplus
}
#endif
#endif
