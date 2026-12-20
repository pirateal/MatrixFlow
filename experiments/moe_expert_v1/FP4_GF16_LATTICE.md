# MatrixFlow FP4 symbol-domain GF(16) lattice

## Why this branch exists

The reversible nonlinear lattice is an exact coordinate transform, but it
does not by itself make a neural operator cheaper. This experiment explores a
different route: use the 4-bit state alphabet as a native computational
algebra. It asks whether MatrixFlow can perform useful cell-level logic
directly on packed 4-bit symbols, rather than treating every nibble as a
small integer that must be expanded before arithmetic.

## Algebra

A symbol is a polynomial with four binary coefficients:

`a = a_0 + a_1 x + a_2 x^2 + a_3 x^3`.

The field is GF(16) = GF(2)[x]/(x^4+x+1).

- Addition is coefficient-wise XOR.
- Multiplication is polynomial multiplication followed by reduction modulo
  `x^4+x+1`.
- Every nonzero symbol has a multiplicative inverse.
- A 16-entry lookup table can implement multiplication exactly.

This is not IEEE FP4, not signed INT4, and not ordinary integer multiply-add.
It is an exact finite-field operation on MatrixFlow's 16-state alphabet.

## Lattice operator

For a weight lattice `W[out,in]` and state vector `x[batch,in]`:

`y[b,o] = XOR_k ( W[o,k] * x[b,k] )` over GF(16).

A 16-entry nonlinear transition/activation table can then be applied to each
output cell. Tensor dimensions can be tiled into cell groups; contractions
can be scheduled across selected axes. The first implementation is a CPU
reference using a 16x16 multiplication table and exact XOR accumulation.

## What this could be useful for

- finite-state neural/reservoir networks;
- exact symbol-domain routing and state transitions;
- parity/error-correction and coding-like transforms;
- logic fabrics where four-bit symbols are native state;
- experimental hardware blocks with nibble-wide datapaths.

It is not a substitute for floating-point transformer GEMM. Conventional
neural networks require calibrated mappings and accuracy studies before this
algebra can be considered as an inference path.

## Tests and interpretation

Tests exhaustively verify the multiplication table against scalar polynomial
arithmetic, identity/zero, nonzero inverses, batched contractions, LUT
activation, and nibble packing. The benchmark records timing and packed
storage bytes, but deliberately makes no speed claim: it is a Python/PyTorch
reference, not an optimized kernel and not an apples-to-apples comparison
against BLAS.

## Next engineering steps

1. Build a fused packed-nibble CPU kernel to avoid expanding symbols to
   uint8 and avoid materializing the full product tensor.
2. Implement the same operator as a CUDA warp primitive and compare throughput
   on the RTX 3060.
3. Train a tiny finite-field reservoir / classifier and measure task accuracy.
4. Explore mixed arithmetic: GF(16) state transitions feeding conventional
   INT4/FP16 accumulation only at selected interfaces.
