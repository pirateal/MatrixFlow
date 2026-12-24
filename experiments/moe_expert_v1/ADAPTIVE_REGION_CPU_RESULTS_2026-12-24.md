# Adaptive Region Execution — CPU CI results

**Date:** 2026-12-24  
**Branch:** `mf-npu/olmoe-expert-v1`  
**Validated commit:** `4e26103cf2615c85480be0da92e30d9f453e066f`  
**Workflow:** [MatrixFlow CPU workflow run 51534497408](https://github.com/pirateal/MatrixFlow/actions/runs/51534497408)

## Validation status

The workflow completed successfully. The run passed the adaptive-region validation, unit tests, CPU tournament, artifact upload, Python compilation, the existing CPU unit-test groups, OLMoE smoke test, multidimensional lattice smoke benchmarks, nonlinear teacher-student demo, 5D cross-expert benchmark, residual/selector comparisons, and CUDA benchmark CLI import check.

This establishes reproducible CPU reference and source-level validation for the tested configurations. It does not establish CUDA execution, a native INT4 kernel, end-to-end language-model quality, or a measured speedup on pretrained weights.

## Adaptive-region tournament result

The uploaded artifact `matrixflow-adaptive-region-cpu-report` was inspected. It contains eight synthetic cases: a deliberately rank-8 structured matrix and an unstructured Gaussian matrix, each evaluated at batch sizes 1, 8, 32 and 128. Matrix shape was 128 x 192. The selector used a 0.5% output-error budget for the structured cases and 2% for unstructured cases.

| Synthetic region | Batch | Selected candidate | Relative output error | Stored bytes | Median reference time |
|---|---:|---|---:|---:|---:|
| Structured | 1 | Randomized SVD rank 8 | 0.00203% | 10,240 | 0.00251 ms |
| Structured | 8 | Randomized SVD rank 8 | 0.00366% | 10,240 | 0.00350 ms |
| Structured | 32 | Randomized SVD rank 8 | 0.00334% | 10,240 | 0.00499 ms |
| Structured | 128 | Randomized SVD rank 8 | 0.00338% | 10,240 | 0.00992 ms |
| Unstructured | 1 | Dense FP32 | 0% | 98,304 | 0.00286 ms |
| Unstructured | 8 | Dense FP32 | 0% | 98,304 | 0.00511 ms |
| Unstructured | 32 | Dense FP32 | 0% | 98,304 | 0.01885 ms |
| Unstructured | 128 | Dense FP32 | 0% | 98,304 | 0.03871 ms |

The structured synthetic matrix selected an SVD rank-8 representation using about **9.6x less resident weight storage** than dense FP32, with output error below the configured budget. The unstructured control correctly retained dense FP32. This is the desired adaptive behaviour: exploit structure when measured, and do not force a decomposition when it fails the contract.

The timing figures are very small NumPy CPU measurements with only five repeats. They are useful as a smoke benchmark, not as a statistically robust speedup claim. Candidate timing can be affected by BLAS implementation, thread count, CPU frequency and timer granularity.

## Important INT4 finding

The current portable INT4 reference stores actual packed nibbles, but unpacks them to a temporary FP32 matrix on every call. In these synthetic tests, INT4 output error was roughly 8–14%, exceeding the 0.5% and 2% error budgets, and unpacking made it substantially slower than dense FP32. It was therefore rejected by the selector in every case.

This is not evidence that INT4 hardware is slow. It shows that a Python/NumPy unpack-to-FP32 reference is the wrong execution path for measuring low-bit compute. The next implementation should decode to integer lanes and accumulate directly by input group, then eventually use a native SIMD/CUDA dot-product kernel. The report must continue to distinguish resident packed storage from temporary decode and accumulation buffers.

## What has been achieved

1. A region-level contract now includes shape, batch profile, error budget and optional storage budget.
2. Dense FP32, packed INT4 and randomized low-rank candidates share one evaluator.
3. Selection uses output error on supplied activations, complete resident candidate bytes and measured CPU time.
4. A known-correct dense fallback remains available.
5. The benchmark evaluates decode and prefill batch profiles separately.
6. CI runs the selector, benchmarks it and uploads a machine-readable report.

## What has not yet been demonstrated

- No pretrained checkpoint weights were loaded in this CI run.
- No real model-captured activations or router decisions were used.
- No perplexity, token-level quality, or end-to-end expert MLP output was measured.
- No native packed-INT4 SIMD or CUDA kernel has been benchmarked.
- No CUDA execution or GPU speedup is claimed.

## Next engineering steps

1. Improve the INT4 CPU reference to use packed storage, temporary signed integer lanes and groupwise scale accumulation without constructing a full FP32 weight matrix.
2. Add the existing 4D shared-basis MatrixFlow lattice (MCLP) as a candidate in the same region tournament, rather than benchmarking it in isolation.
3. Extend candidate reports to include peak scratch bytes and estimated bytes read/written, not just resident storage.
4. Add a manually dispatched real-checkpoint workflow for the small MIT-licensed TinyMoE checkpoint; download one shard/projection at a time and upload only compact analysis reports.
5. Capture real expert inputs from model inference. Gaussian probes remain useful for smoke tests but cannot support quality claims.
6. Compare dense, INT4, randomized SVD, MCLP, shared-expert lattice and residual hybrids on identical held-out activations.
7. Optimize the winning CPU kernel before porting its semantics to CUDA.

## Reproduction

From repository root:

```bash
python -m unittest -v experiments.moe_expert_v1.test_matrixflow_adaptive_region
python experiments/moe_expert_v1/benchmark_adaptive_region.py --warmup 1 --repeats 5 --output adaptive_region_cpu_report.json
```
