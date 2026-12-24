# Expert-Axis Decomposition (EAD) — design note

## Motivation

The first real 5D shared-expert experiment tried to reuse spatial row/column
bases across experts. On the tested TinyMoE layer-0 projections, its base
reconstruction error was above 98%, so the selector correctly rejected it.

EAD moves the shared axis from the matrix's spatial dimensions to the expert
dimension. For a bank of E matrices, each with O outputs and I inputs:

`W[e,o,i] = M[o,i] + Σ(r=1..R) A[e,r] B[r,o,i]`

- `M`: common expert-bank mean.
- `B`: shared expert-variation matrices.
- `A`: compact per-expert coefficients.
- `R`: number of retained expert-variation modes, bounded by E−1 after
  centering.

The decomposition is fitted offline from the small E×E Gram matrix of
centered, flattened experts. This avoids forming a large SVD of the
(E × OI) matrix.

## Direct routed execution

For input vector `x`, compute the common projection and each variation
projection once:

`z0 = x Mᵀ`

`zr = x Brᵀ`

For a selected expert e:

`ye = z0 + Σr A[e,r] zr`

For top-k routing:

`y = Σ(k=1..K) gate[k] y(expert[k])`

This is not the same as reconstructing each expert matrix and then running a
dense GEMM. The direct path reuses the common and variation projections across
all experts selected for a token. The CPU reference includes a direct routed
implementation and a numerical equivalence test against its reconstructed
weight-bank reference.

## Storage and compute model

With FP16 factors, approximate resident storage is:

`S_EAD = 2(OI) + 2R(OI) + 2ER bytes`

versus:

`S_dense_FP16 = 2EOI bytes`

Ignoring coefficients and alignment, the storage ratio is approximately
`E/(R+1)`. This is only useful when the expert variation rank is genuinely
small.

For each token, direct projection performs roughly `(R+1)OI` multiply-add
work plus coefficient mixing, versus `KOI` for K separately selected dense
experts. Therefore the compute advantage depends on R relative to K. For the
TinyMoE top-2 case, rank 1 is roughly compute break-even before memory and
dispatch effects; rank 2 or higher may trade additional arithmetic for lower
weight storage. Larger top-k routing gives more opportunity to reuse the
shared projections.

## Selection policy

EAD is a candidate representation, not a universal replacement. A future
Adaptive Region Execution selector should compare:

1. Dense FP16/BF16.
2. Packed groupwise INT4.
3. EAD at several ranks.
4. EAD plus a sparse or quantized residual, only when the residual improves
   held-out output error enough to justify its bytes and execution cost.

Reject EAD when it fails an output-error budget, exceeds the storage budget,
or costs more than the selected dense/quantized path on the target backend.
Always retain a dense or validated quantized fallback.

## Validation status and limits

The real-checkpoint experiment analyses all eight layer-0 experts for each
of w1/w2/w3, reports pairwise centered expert similarity, and sweeps ranks
0, 1, 2, 4, 6 and E−1. It uses seeded Gaussian activations and random top-k
routes, not model-captured hidden states or router decisions. The CPU
implementation is a correctness/reference path, not an optimized SIMD/CUDA
kernel. No perplexity or end-to-end model-quality claim follows from these
measurements.

Next validation gates:
- Inspect rank/error/storage curves and centered expert similarity.
- Capture actual hidden states at expert inputs and actual router decisions.
- Evaluate held-out output error under real token traffic.
- Add quantized basis storage and residual-selection candidates.
- Implement a fused CPU SIMD path, then compare a CUDA kernel against dense
  GEMM with identical shapes, batch sizes and numerical tolerances.
