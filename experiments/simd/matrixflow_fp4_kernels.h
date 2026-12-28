#ifndef MATRIXFLOW_FP4_KERNELS_H
#define MATRIXFLOW_FP4_KERNELS_H
#include <stddef.h>
#include <stdint.h>

typedef void (*mf_fp4_add_fn)(const uint8_t *a, const uint8_t *b, uint8_t *out, size_t n);
typedef void (*mf_fp4_lane_add_fn)(const uint8_t *a, const uint8_t *b,
                                   uint8_t *sum, uint8_t *carry_flags, size_t n);
typedef struct {
    const char *name;
    mf_fp4_add_fn add_base16;
    mf_fp4_lane_add_fn add_independent_lanes;
} mf_fp4_backend;

/* Base-16 two-digit addition: carry propagates from low nibble to high nibble. */
void mf_fp4_add_scalar(const uint8_t *a, const uint8_t *b, uint8_t *out, size_t n);

/* Independent FP4 lanes: each nibble is added separately. carry_flags[i]
 * bit 0 is the low-nibble carry and bit 1 is the high-nibble carry.
 */
void mf_fp4_add_lanes_scalar(const uint8_t *a, const uint8_t *b,
                             uint8_t *sum, uint8_t *carry_flags, size_t n);
/* Optional Linux/AArch64 SVE functions, weak-linked for portability. */
void mf_fp4_add_sve(const uint8_t *a, const uint8_t *b, uint8_t *out, size_t n);
void mf_fp4_add_lanes_sve(const uint8_t *a, const uint8_t *b,
                          uint8_t *sum, uint8_t *carry_flags, size_t n);

mf_fp4_backend mf_fp4_choose_backend(void);
size_t mf_fp4_available_backends(mf_fp4_backend *out, size_t capacity);
#endif
