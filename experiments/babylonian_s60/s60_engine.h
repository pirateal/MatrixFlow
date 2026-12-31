#ifndef MATRIXFLOW_BABYLONIAN_S60_ENGINE_H
#define MATRIXFLOW_BABYLONIAN_S60_ENGINE_H

#include <stddef.h>
#include <stdint.h>
#include "s60_dispatch.h"

typedef struct S60Engine S60Engine;

/* Scratch storage is allocated once and reused across execute calls. */
S60Engine *s60_engine_create(size_t max_digits);
void s60_engine_destroy(S60Engine *engine);

/*
 * Computes stages of independent base-60 digit additions:
 * stage 0: a[i] + b[i] + carry_in[i]
 * stage k>0: previous_sum[i] + c[i] + previous_carry[i]
 * Each stage emits sum digit 0..59 and carry 0..1.
 *
 * Returns the kernel actually executed, or -1 on invalid input/allocation.
 * Inputs and outputs must each contain n bytes; n <= engine capacity.
 */
int s60_engine_execute(S60Engine *engine, const S60Workload *workload,
                       const uint8_t *a, const uint8_t *b,
                       const uint8_t *c, const uint8_t *carry_in,
                       uint8_t *sum_out, uint8_t *carry_out,
                       size_t n);

/* Explicit kernel selection for qualification and benchmarking. */
int s60_engine_execute_kernel(S60Engine *engine, S60Kernel kernel,
                              const uint8_t *a, const uint8_t *b,
                              const uint8_t *c, const uint8_t *carry_in,
                              uint8_t *sum_out, uint8_t *carry_out,
                              size_t n, size_t chain_stages,
                              size_t tile_elements);

#endif
