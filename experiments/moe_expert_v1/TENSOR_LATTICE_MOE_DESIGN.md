# MCLP-MoE: Five-Dimensional Cross-Expert Lattice

## Research question

A Mixture-of-Experts model contains a bank of projection matrices with common
shapes. A normal dense MoE implementation treats each expert projection as a
separate matrix. MatrixFlow can ask a different question:

**Do selected experts share useful multidimensional input and output subspaces?**

If they do, their expert dimension can be added to the MCLP lattice. This
creates a 5D representation that shares basis transforms across experts while
retaining expert-specific coupling cores.

This is a testable hypothesis, not an assumption about pretrained weights.

## 1. Five-dimensional weight geometry

For expert e, output cell r, input cell c, and local coordinates a,b:

    W[e,r,c,a,b]

The local dense tile is approximated by:

    W[e,r,c] ≈ A[r] × C[e,r,c] × B[c]

where:

- A[r] is an output basis shared across all experts for output cell r.
- B[c] is an input basis shared across all experts for input cell c.
- C[e,r,c] is a small interaction core specific to expert e and lattice
  coordinate (r,c).

The expert axis adds another dimension to the earlier 4D matrix lattice. It
does not mean every expert has identical weights: expert-specific cores retain
their unique learned transformations.

## 2. The key MoE reuse opportunity

For one token hidden state x, split it into input cells and compute:

    z[c] = B[c] × x[c]

The same z[c] can then be reused by all selected top-k experts:

    h[e,r] = sum over c of C[e,r,c] × z[c]
    y[e,r] = A[r] × h[e,r]

Only the selected experts' small core banks are accessed. This is the
cross-expert reuse that does not appear when every expert is represented as an
independent matrix.

For a typical gated expert with gate, up and down projections:

    gate[e] = lattice_gate(e, x)
    up[e]   = lattice_up(e, x)
    h[e]    = SiLU(gate[e]) × up[e]
    down[e] = lattice_down(e, h[e])
    output  = sum over selected e of router_weight[e] × down[e]

The gate and up banks receive the same token vector. Their shared input bases
can be computed once per bank and reused across the selected experts.
Down-projection inputs are different for each expert because each expert has
its own intermediate activation; down bases are still shared as parameters,
but the input latent must be computed for every selected expert activation.

## 3. Adaptive representation selection

The offline decomposition fits common bases by accumulating covariance over
the entire expert bank and refining the output/input subspaces in alternating
passes. It compares three representations:

1. **Shared expert lattice only.** Use FP16 bases and expert-specific FP16
   cores when the base reconstruction meets the configured error tolerance
   and is smaller than the packed INT4 control.
2. **Shared expert lattice plus INT4 residual.** Quantise the residual after
   shared-lattice reconstruction, but keep the hybrid only if its measured
   error improves over plain INT4 by the required margin and its storage fits
   the FP16 budget.
3. **Plain INT4 fallback.** If shared bases do not help, reject the lattice and
   store the ordinary packed-INT4 bank.

This is important for real models: some layers or experts may share useful
structure while others do not. A hybrid engine can choose per-bank or
eventually per-layer/per-expert representations instead of forcing one format.

The residual is lossy and must be counted in both storage and compute. A dense
INT4 residual still needs a near-dense correction projection. It can make the
hybrid much more accurate, but it can also erase most of the lattice's
theoretical MAC saving. The current CPU reference explicitly adds that
correction. It would be misleading to quote base-only MAC counts for a
lattice-plus-residual execution.

## 4. CPU reference and tests

matrixflow_moe_lattice.py implements the offline 5D bank decomposition,
adaptive representation selection, shared input projection, selected expert
core lookup, residual correction, top-k outputs and router-weighted aggregation.

matrixflow_neural_moe.py implements the trainable version. It has shared
row/column bases and expert-specific trainable core banks. Optional nonlinear
cell gates add a learned, sample-dependent nonlinearity at each lattice edge.
MatrixFlowCrossLatticeMoEBlock composes gate, up and down expert banks.

The CPU tests validate:

- Shared-basis decomposition on an intentionally structured expert bank.
- Accuracy of selected expert outputs against the dense synthetic teacher.
- Router-weighted top-k aggregation.
- Adaptive lattice-plus-residual selection when it improves over plain INT4.
- Automatic plain-INT4 fallback for unrelated/unstructured experts.
- Selected-expert index validation.
- Trainable per-token routing, selected expert gradients, and the complete
  gate/up/down nonlinear MoE block.
- Parameter-count comparison for a 64-expert OLMoE-shaped bank.

Run:

    python -m unittest -v experiments.moe_expert_v1.test_matrixflow_moe_lattice experiments.moe_expert_v1.test_matrixflow_neural_moe
    python experiments/moe_expert_v1/benchmark_moe_lattice.py

## 5. Synthetic CPU findings

The repeatable CPU benchmark uses eight small experts, each with weight shape
128 × 256, 32 × 64 output/input tiles, rank 4, and top-3 selection. The
structured control uses common row/column bases, expert-specific random cores,
and small Gaussian noise. An unrelated Gaussian bank is the fallback control.

### Shared-basis synthetic bank

| Metric | Result |
|---|---:|
| Selected representation | Shared lattice + INT4 residual |
| Base-only relative L2 error | 0.05592 |
| Hybrid relative L2 error | 0.00602 |
| Plain INT4 relative L2 error | 0.10413 |
| Hybrid storage | 146,432 bytes |
| Dense FP16 storage | 524,288 bytes |
| Storage reduction vs FP16 | 3.58× |
| Top-k output relative L2 error | 0.00644 |
| Router-weighted output relative L2 error | 0.00558 |

The hybrid reduced the weight error by about 17.3× compared with the plain
INT4 control on this deliberately structured synthetic bank. This is a
mechanism demonstration, not a result on trained experts.

### Unstructured control

The unrelated random expert bank selected int4_fallback: the shared lattice
was discarded, and the engine kept plain INT4. The fallback produced the
same quantisation error as its INT4 control. This demonstrates the selector's
guard against adding a useless factorisation.

### CPU timing

For the small structured bank and batch of four, the measured median CPU time
was about 0.48 ms for three dense expert projections and 4.21 ms for the Python
lattice-plus-residual reference. The current CPU implementation is slower,
not faster. It contains multiple small PyTorch contractions and a residual
correction; it is a correctness/reference implementation, not a tuned CPU
kernel. The purpose of the CPU phase is to validate the mathematics and
routing semantics before writing a fused CUDA version.

## 6. OLMoE-shaped theoretical architecture count

For a 64-expert bank with hidden size 2,048, intermediate size 1,024,
input/output tiles 128/64 and ranks 8/8, one trainable linear cross-lattice
projection bank contains approximately 1,204,224 parameters, compared with
134,217,728 parameters for independent dense expert matrices. That is about
111.46× fewer parameters for this parameterisation.

For top-8 routing, the base-only contraction's approximate MAC model is:

- Shared input-basis projection: 16,384 MACs per token.
- Expert-specific core work: 16,384 MACs per selected expert.
- Output-basis expansion: 8,192 MACs per selected expert.
- Dense top-8 projections: 16,777,216 MACs.
- Lattice base-only path including the shared input projection: 212,992 MACs.

This is a theoretical arithmetic count for the base-only approximation,
about 78.77× fewer MACs for those dimensions. It excludes routing, activation,
normalisation, memory/layout costs, and the cost of any residual correction.
It is not a measured speedup. A residual-bearing representation must add
its correction projection to the count and may lose most of this advantage.

## 7. How this becomes hardware

A GPU implementation should not translate the Python loops literally. The
dataflow suggests a dedicated lattice engine:

1. **Input projector:** stage one token or a token tile and calculate the
   shared B[c] × x[c] latent once.
2. **Expert core gather:** fetch only selected experts' C[e,r,c] cores.
3. **Cross-lattice contraction:** combine input-cell latents with expert cores.
4. **Output expander:** apply shared A[r] bases and write selected expert
   outputs.
5. **Residual path:** execute only for layers selected by the accuracy policy.
6. **Router reduction:** multiply expert outputs by routing weights and sum.

The first GPU kernel should benchmark base-only and residual-bearing paths
separately. It should compare against a fair dense FP16/BF16 baseline and
against quantised production kernels. The performance report must separate
kernel time from launch and Python overhead.

For a GPU prefill, input projector results can be batched across tokens. For
single-token decode, a GEMV-oriented tile schedule and cache locality matter
more. Later, repeated expert core access may justify an expert-core cache or
persistent work queue.

## 8. Limitations and next experiments

- No pretrained OLMoE expert bank has yet been decomposed. Synthetic matrices
  are only a test fixture.
- No representative real model activations have been used for output
  calibration.
- The trainable neural bank has not been trained on language modelling data.
- The CPU reference is not accelerated and does not predict CUDA performance.
- The shared input transform is reusable for gate/up experts receiving the
  same token state. Down projection inputs differ by expert.
- The residual correction is a major performance consideration.
- No GPU kernel for the 5D lattice has been written yet.

Next steps:

1. Load all expert gate/up/down weights from one OLMoE layer and fit shared
   bases jointly across the expert bank.
2. Measure base-only error before enabling residuals; sweep tile sizes and
   ranks independently for gate, up and down.
3. Capture representative router-selected hidden states and measure actual
   layer output error.
4. Investigate per-expert sparse residuals, low-rank residual cores, and
   2-/3-bit residual codebooks to avoid a dense correction.
5. Implement CPU batched tensor contractions, then a fused CUDA input-projector
   plus core-gather kernel.
6. Compare decoded tokens/sec, prefill throughput, HBM bytes, cache traffic,
   and expert activation accuracy against the dense and quantised baselines.

The main hypothesis is not simply that experts can be compressed. It is that
**expert selection creates an opportunity to share multidimensional transforms
across the experts that are active for the same token.** The shared input
projector is the key structural change.


## 9. Sequence axis: the runtime 6D lattice field

The weight bank remains a 5D object, but transformer inference adds token and
batch axes to the live computation. Let X[b,t,c,j] be the input tile for batch
item b, token t, input cell c and local feature j. The shared input projector
creates:

    Z[b,t,c,q_i] = sum_j B[c,q_i,j] × X[b,t,c,j]

For each token, the router chooses a sparse set of experts k. The cross-cell
message field is:

    M[b,t,k,r,c,q_o]
      = sum_q_i C[e(b,t,k),r,c,q_o,q_i] × Z[b,t,c,q_i]

This is a six-axis runtime field:

    [batch, token, selected_expert, output_cell, input_cell, output_latent]

The input latent Z is independent of selected expert and is reused across k.
The core lookup is sparse in the selected-expert axis: only top-k core banks
are gathered, not all 64 experts. The output-cell contraction then reduces
the input-cell axis and expands output latents through the shared A[r] basis.

The CPU references now accept token sequences shaped [batch, sequence, hidden]
and per-token expert IDs shaped [batch, sequence, top_k]. The trainable
MatrixFlowCrossLatticeMoEBlock also supports sequence-shaped routing weights.
The tests exercise a 2 × 3 token batch where each token has its own two
selected experts.

A future accelerator can tile batch and sequence together for the shared input
projection, then distribute sparse expert-core work across compute units.
This separates the high-reuse input transform from the sparse expert-specific
contraction. For autoregressive decode, the sequence tile may be one token;
for prefill, it may be a larger block of tokens. Scheduling and cache policy
should differ between those operating modes.


## 10. Sparse residual field: an accuracy/traffic control

A full INT4 residual restores nearly all of the information lost by a low-rank
base, but it also asks the compute unit to perform a near-dense correction.
That can erase much of the theoretical MAC reduction. The next change is to
treat the residual as a sparse multidimensional field:

    R_sparse[e, r, c] -> packed INT4 tile + scale metadata

Each residual block is identified by three lattice coordinates:
expert, output cell, and input cell. The selector ranks residual tiles by
Frobenius energy and retains only the highest-energy fraction. A selected
expert visits only its stored residual coordinates; absent blocks contribute
zero correction.

Each stored tile includes:

- a compact int16 triplet (expert, output cell, input cell);
- one packed signed-INT4 tile;
- one FP16 scale per output row.

The current representation is an explicit sparse block list rather than a
dense bitmap. This avoids paying one metadata entry for every empty tile and
allows the execution engine to gather only active correction blocks. A future
GPU kernel should sort/group this list by expert and output cell, coalesce
input-cell loads, and fuse the correction accumulation with the lattice base
path.

### Adaptive selector

The residual selector evaluates several keep fractions and chooses the
smallest representation that meets both a maximum reconstruction-error
target and a minimum improvement over plain INT4:

1. **Base only** when the shared lattice already meets the requested error.
2. **Base + sparse INT4 residual** when a subset of residual tiles reaches the
   error target within the storage budget.
3. **Plain INT4 fallback** when the bank is unstructured or no sparse residual
   meets the target.

The fallback is important. Sparse lattice correction must not be forced onto
a layer whose residual is diffuse across almost every tile.

### CPU mechanism test

On the same deliberately structured 8-expert synthetic bank used by the prior
5D experiment (each expert 128 × 256, tile 32 × 64, rank 4), a 4% weight
relative-L2 target selected 64 of 128 residual tiles:

| Representation | Relative L2 error | Storage |
|---|---:|---:|
| Shared lattice base only | 0.05592 | 7,168 B |
| Lattice + full INT4 residual | 0.00602 | 146,432 B |
| Lattice + 50% sparse INT4 residual | 0.03928 | 77,184 B |
| Plain INT4 bank | 0.10413 | 139,264 B |

The sparse representation uses about 6.79× less storage than dense FP16,
compared with about 3.58× for the full-residual hybrid. It stores half as
many residual tiles as the full residual and reduces weight-space error by
about 62% relative to plain INT4. The full residual is more accurate; this
design deliberately trades some accuracy for fewer correction tiles.

The CPU reference also exercised per-token top-k routing and sequence-shaped
inputs. Output relative-L2 error on deterministic random test tokens was
around 3–5% for this configuration, depending on the selected activations.
That is consistent with, but not identical to, the weight reconstruction
metric.

The random/unstructured control selected plain INT4 fallback instead of
retaining a lattice plus a dense residual. This is the intended adaptive
behaviour.

### What is not yet proven

- The synthetic bank has deliberately shared structure. The numbers do not
  show that trained OLMoE experts have the same residual distribution.
- Residual blocks are selected by weight-space energy, not yet by their
  contribution to actual model activations. A lower weight error need not
  produce a proportional change in token/logit error.
- The CPU block-loop is a correctness reference, not a performance kernel.
- Sparse gather indirection may cost more than it saves unless active blocks
  are laid out for coalesced memory transactions and fused into the base path.

### Next improvement: activation-aware residual importance

With representative hidden states X_c for input cell c, score residual block
R[e,r,c] by expected output correction energy:

    score[e,r,c] = mean_x ||R[e,r,c] × x_c||_2^2

This is a more meaningful ranking for inference than the raw weight norm. It
allows the same byte budget to preserve blocks that affect real activations,
rather than blocks that merely have large coefficients. The next calibration
pass should compare weight-energy ranking against activation-energy ranking,
then measure expert output and logit error on real model activations.
