# MatrixFlow Adaptive Region Execution (ARE) — Architecture Proposal v0.1

## Thesis

A neural network is not one homogeneous matrix workload. Its regions have
different algebra, data reuse, sparsity, numerical sensitivity, shape, and
execution dependencies. MatrixFlow should compile a network into a map of
regions and select a representation and execution plan for each region.

**The unit of adaptation is a region, not necessarily a whole layer.** One
projection may contain multiple regions; several experts may share a basis.
The goal is to choose the least expensive valid plan under explicit accuracy
and memory constraints, not to force every region into a MatrixFlow lattice.

This is an architecture proposal and roadmap, not a claim that the selector or
hardware is already implemented.

## 1. Region descriptor

Every candidate region records:

- operation family: dense/gated projection, attention projection, normalization,
  activation, reduction, router, embedding, or residual path;
- logical shape, tensor axes, tile geometry, alignment and batch/token count;
- weight profile: rank spectrum, block sparsity, outliers, cross-expert
  similarity and quantization sensitivity;
- activation profile: magnitude distribution, channel energy, sparsity and
  calibration-profile identifier;
- reuse scope: within token, across tokens, gate/up, experts or layers;
- numerical contract: held-out output error budget and accumulation precision;
- target constraints: CPU cache/SIMD, GPU registers/shared memory, launch cost,
  available kernels and scratch-space budget.

Descriptors must be measured from the actual model and workload, not inferred
solely from layer names.

## 2. Candidate representation families

| Candidate | Best-fit signal | Execution shape | Main risk |
|---|---|---|---|
| Dense FP16/BF16 | Irregular or accuracy-sensitive weights | GEMM/GEMV | Bandwidth/storage |
| Packed signed INT4 | Broad quantization tolerance | Fused nibble decode + dot | Quantization error, scale traffic |
| Tucker / MCLP 4D | Shared input/output subspaces across tiles | Input projection → cell cores → output expansion | Factor overhead, rank mismatch |
| CP / six-axis braid | Strong multi-axis low-rank structure | Latent contractions across axes | Fit instability, rank sensitivity |
| Shared-expert 5D lattice | Similar subspaces across expert banks | Shared input basis + selected expert cores | Basis may not generalize |
| Lattice + sparse/block residual | Structured base with localized exceptions | Base contraction + selected residual tiles | Gather overhead, residual density |
| Lattice + dense INT4 residual | Accuracy need after useful base | Base + packed correction | Correction may erase MAC savings |
| Sparse/block dense | Stable block sparsity | Skip empty blocks | Metadata and irregular access |
| Specialized vector/reduction | Activation, normalization, router, short reductions | Vector/reduction pipeline | Fusion boundaries and launch cost |

Existing MCLP, 5D MoE lattice, six-axis CP, INT4 and activation-aware residual
experiments are candidate families, not universal defaults.

## 3. Two-stage adaptive compiler

### Offline analysis and plan construction

1. Trace the model into an operation graph and tensor dependencies.
2. Partition it into candidate regions while preserving fusion opportunities:
   gate + up + SiLU + product, Q/K/V projections, residual/normalization.
3. Collect multiple calibration profiles: prompt prefill, single-token decode,
   and distinct channel/token distributions.
4. Characterize weights and activations: rank spectra, block energy, outliers,
   quantization error, activation-weighted residual impact and cross-expert
   subspace similarity.
5. Fit candidates offline; keep fitting time separate from inference cost.
6. Evaluate candidates on identical held-out activations and numerical contracts.
7. Emit a region plan: format, tile sizes, ranks, residual map, kernel,
   scratch-space estimate and known-correct fallback.
8. Validate the complete graph, not just isolated weight reconstruction.

### Runtime

Runtime reads the plan and dispatches selected kernels. It must not run SVD,
CP fitting or expensive candidate search in the token-generation hot path.
Cheap runtime variants may select pre-measured prefill/decode kernels,
batch-size variants or skip known-empty residual blocks. Every choice must
preserve the numerical contract.

## 4. Selection objective

For region r and candidate plan p, measure:

- E(r,p): held-out output error, not merely weight reconstruction error;
- M(r,p): resident bytes including scales, indices, factors, residuals,
  padding, alignment and metadata;
- B(r,p): estimated bytes moved;
- C(r,p): measured backend execution cost including launch/conversion overhead;
- F(r,p): offline fitting/preparation cost, tracked separately and amortized
  only when reuse justifies it.

Choose:

    p* = argmin_p C(r,p)
    subject to E(r,p) <= error_budget(r)
               M(r,p) <= memory_budget(r)
               p is supported by the target backend

For model-wide planning, account for shared factors once and enforce a global
memory budget. Use measured backend calibration rather than treating MAC
counts and latency as interchangeable.

Conservative selection rules:
- compare with dense and packed-INT4 baselines;
- reject candidates that do not improve the constrained objective;
- retain a known-correct fallback;
- record rejection reasons;
- never infer speedup from parameter count or theoretical MAC reduction.

## 5. Activation-aware residuals

For residual block R_j and calibration activations X, a basic impact score is:

    s_j = || R_j X^T ||_F

For multiple profiles X_k, use either a weighted score or a conservative
worst-profile score:

    s_j = max_k w_k || R_j X_k^T ||_F

The profile set, weights, and held-out validation must be recorded. Compare
no residual, sparse blocks, low-rank residual and packed INT4 residual. A
dense INT4 correction must be charged for its complete read and compute cost;
it is not a free accuracy patch.

## 6. Region boundaries and fusion

Avoid tiny regions whose dispatch cost exceeds their savings. Partitioning
must consider fusion, shared gate/up input projection, selected-expert reuse,
attention's distinct Q/K/V/score/softmax/value stages, bandwidth-bound
normalization/activation, routing reductions, prefill GEMM versus decode GEMV,
scratch buffers, layout conversion and synchronization.

Storage representation and execution kernel are related but distinct choices:
a compressed representation may still require a specialized fused kernel.

## 7. Heterogeneous MatrixFlow fabric

The NPU should be cooperating logical units behind one region-plan interface:

1. Dense tile engine — conventional SIMD/vector or matrix multiply.
2. Packed low-bit engine — nibble decode, group scales, integer dot, FP32 sum.
3. Lattice projector — shared input projection and output expansion.
4. Cross-cell core engine — per-cell couplers and reuse-aware scheduling.
5. Sparse/residual engine — block map, residual gather and correction.
6. Vector/activation engine — SiLU, sigmoid, normalization, elementwise product.
7. Router/dispatch unit — expert gather, weighted aggregation, sequencing.
8. Local-memory controller — scratchpad/cache residency and latent reuse.

These are logical units; initial implementations may be CPU and CUDA kernels.
Hardware should follow measured traffic, utilization and end-to-end latency.

## 8. CPU-first milestones

1. **Region inventory:** model-independent descriptor and JSON plan schema;
   serialization and validation tests, no CUDA dependency.
2. **Candidate evaluator:** common interface for dense, INT4, MCLP, CP,
   shared-expert and residual candidates. Same inputs, warmup, repeated timing,
   output error, temporary memory and complete storage accounting.
3. **Selector/verifier:** constrained selection, rejection explanations,
   error/memory budget tests, unstructured controls and dense fallback.
4. **Real checkpoint profiling:** measure real gate/up/down weights and,
   where possible, representative hidden states. Gaussian probes are not
   substitutes for model activations in quality claims.
5. **Fused kernels:** after CPU semantics and real-weight evidence, implement
   fused CPU then CUDA paths. Measure prefill and decode separately on RTX 3060.
6. **Model runtime:** router, expert scheduling, attention, normalization,
   residuals, KV cache and tokenizer/runtime boundaries. Report tokens/s,
   first-token latency, peak memory and quality deltas.

## 9. Required report

Record commit SHA, commands, library versions, hardware, checkpoint/tensor
names, shapes, calibration and held-out provenance, candidate parameters,
complete storage, weight and output errors, batch-1 decode and prefill timings,
warmup/repetition/synchronization, temporary memory, bytes moved, conversions,
baseline and limitations. Label synthetic versus pretrained data explicitly.

Never label theoretical MAC reduction, parameter reduction, synthetic tests or
an unfused reference as measured acceleration.

## 10. Immediate experiment: per-region tournament

Use one real MoE expert and compare gate, up, down, optional fused gate/up,
and complete gate → SiLU/product → down. Candidate methods: dense FP16,
packed INT4, 4D MCLP, six-axis/CP where geometry permits, and lattice plus
residual. Evaluate identical weights and representative activations. First
produce correctness, quality and storage reports; then benchmark CPU. Only
candidates that win the constrained selector proceed to CUDA fusion.

This directly tests the central claim: neighboring regions may select
different representations, and even one projection may contain multiple
regions with different computational structures.

## 11. Evidence and open questions

Existing repository experiments demonstrate mechanisms on controlled synthetic
data: 4D shared-basis selection with INT4 fallback, 5D cross-expert shared
input bases, six-axis CP, activation-aware residual selection and multi-profile
calibration. They also show limits: unfused Python/PyTorch lattice paths can
be slower than dense BLAS; residual correction can erase theoretical MAC
savings; synthetic structure does not prove pretrained weights share it.

Decisive unknowns:
1. Which structures occur in actual pretrained expert and attention weights?
2. Do activation-aware residuals remain useful on real hidden-state profiles?
3. Is shared-basis reuse sufficient to offset factor/core traffic?
4. Which region sizes amortize dispatch and fusion overhead?
5. Does CPU and CUDA need different representation choices?

Answer these with reproducible per-region measurements, not an assumption that
one decomposition wins everywhere.
