# Reversible nonlinear FP4 state lattice

## Scope and terminology

This experiment treats FP4 as MatrixFlow's 16-symbol state alphabet (0..15).
It is deliberately distinct from IEEE FP4 floating point and from signed INT4
weight quantisation. Values are stored as nibbles, two states per byte.

## Axis shear

For one axis, let the states be x[0],...,x[n-1]. The forward transform is

`y[0] = x[0]`
`y[i] = x[i] XOR f(x[i-1])`, for i > 0

where `f(v) = (5v + 3) mod 16`.

The forward sweep runs from high indices to low indices, so each predecessor
is still the original state when read. The inverse sweep runs low to high:

`x[i] = y[i] XOR f(x[i-1])`

Because 5 is coprime to 16, f is a permutation of the 16 states. The shear is
bijective even without relying on f being invertible; only the predecessor
must be available unchanged during inverse reconstruction.

Applying these shears over multiple tensor axes creates a reversible
multidimensional coupling. The inverse applies the axes in reverse order.

## What this demonstrates

- Exact lossless mixing of 4-bit symbols across multiple dimensions.
- A nonlinear dependency between neighbouring lattice cells.
- A compact physical representation: two 4-bit states per byte.
- A deterministic inverse, with no learned decoder and no information loss.

## What it does not demonstrate

- No reduction in information content or storage beyond nibble packing.
- No faster neural-network inference yet.
- No equivalence to FP4 floating-point arithmetic.
- No claim that the transformed representation is directly suitable for
  conventional GEMM. It may instead support structured routing, reversible
  feature mixing, cache-local transforms, or a new cell-level operator.

## Research question

Can a network layer operate on the transformed lattice without first
reconstructing every original state? If an operator commutes with, or can be
expressed efficiently in, this reversible basis, the transform may expose
computational structure rather than merely rearrange data.

The next experiment should compare a dense reference with (a) transform ->
dense operator -> inverse and (b) a fused operator directly in the transformed
basis. Only (b) can potentially justify the transform's overhead.
