#ifndef MATRIXFLOW_FP4_FUSED_ALU_H
#define MATRIXFLOW_FP4_FUSED_ALU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* MatrixFlow's four-bit ALU operation selector:
 * 0 = ADD modulo 16, 1 = XOR, 2 = AND, 3 = OR.
 * This is a four-bit Boolean/logic datapath, not IEEE FP4.
 *
 * ABI is deliberately simple for later QNN UDO/HTP wrapping:
 *   inputs: A[N] u8, B[N] u8, OP[N] u8
 *   output: Y[N] u8 (only low four bits are meaningful)
 * The function performs no allocation and has no global state.
 */
int matrixflow_fp4_fused_alu_u8(
    const uint8_t *a,
    const uint8_t *b,
    const uint8_t *op,
    uint8_t *y,
    size_t count);

#ifdef __cplusplus
}
#endif
#endif
