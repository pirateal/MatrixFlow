#ifndef MATRIXFLOW_FP4_KERNELS_H
#define MATRIXFLOW_FP4_KERNELS_H
#include <stddef.h>
#include <stdint.h>
typedef void (*mf_fp4_add_fn)(const uint8_t *a, const uint8_t *b, uint8_t *out, size_t n);
typedef struct { const char *name; mf_fp4_add_fn add; } mf_fp4_backend;
/* One byte stores two FP4 values: low nibble then high nibble. */
void mf_fp4_add_scalar(const uint8_t *a, const uint8_t *b, uint8_t *out, size_t n);
mf_fp4_backend mf_fp4_choose_backend(void);
size_t mf_fp4_available_backends(mf_fp4_backend *out, size_t capacity);
#endif
