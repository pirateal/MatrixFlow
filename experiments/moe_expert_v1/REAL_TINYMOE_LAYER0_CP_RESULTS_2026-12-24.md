# Real TinyMoE checkpoint — six-axis CP result

**Date:** 2026-12-24  
**Checkpoint:** `FlameF0X/TinyMoE-100m-2x8-retrained`  
**Checkpoint file:** `model.safetensors` (downloaded by GitHub Actions)  
**Workflow:** [Real checkpoint CPU validation run 51535453181](https://github.com/pirateal/MatrixFlow/actions/runs/51535453181)  
**Artifact:** `matrixflow-real-tinymoe-cpu-reports`  
**Layer:** 0  
**Projections:** `w1`, `w2`, `w3`  
**Experts:** 0 and 1 per projection  
**Device:** GitHub Actions CPU  
**CP rank:** 4  
**ALS iterations:** 30

## What ran

The workflow downloaded the actual public Safetensors checkpoint and read six learned expert matrices: two experts for each of the three Mixtral-style projections. The six-axis mapping was checked on the actual tensors, and each matrix was fitted with a rank-4 six-axis CP model. The report also timed dense FP32 and CP projection for a batch of 16.

This is the first actual pretrained-weight analysis in this branch. It is not an end-to-end model run: the activation vectors were seeded Gaussian probes, not hidden states captured from TinyMoE inference.

## Result: rank-4 six-axis CP is too aggressive

| Projection | Weight shape | Dense FP32 bytes | CP factor bytes | Storage ratio | Weight relative error | Random-probe output error | Dense median | CP median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| w1 (expert 0) | 768 x 384 | 1,179,648 | 832 | 1,417.8x | 0.99916 | 0.99931 | 0.107 ms | 0.197 ms |
| w1 (expert 1) | 768 x 384 | 1,179,648 | 832 | 1,417.8x | 0.99914 | 0.99898 | 0.105 ms | 0.189 ms |
| w2 (expert 0) | 384 x 768 | 1,179,648 | 832 | 1,417.8x | 0.99903 | 0.99865 | 0.095 ms | 0.177 ms |
| w2 (expert 1) | 384 x 768 | 1,179,648 | 832 | 1,417.8x | 0.99918 | 0.99807 | 0.095 ms | 0.178 ms |
| w3 (expert 0) | 768 x 384 | 1,179,648 | 832 | 1,417.8x | 0.99921 | 0.99968 | 0.100 ms | 0.192 ms |
| w3 (expert 1) | 768 x 384 | 1,179,648 | 832 | 1,417.8x | 0.99910 | 0.99860 | 0.103 ms | 0.192 ms |

The reconstruction errors are effectively 100%. The 1,418x storage ratio is therefore not useful compression: the representation has discarded almost all of the matrix. The CP projection path was also approximately 1.8–1.9x slower than dense FP32 in this unfused CPU reference.

## Why this happened

The current six-axis shape factorization gives the 384-wide input side an axis of length 4. The implementation therefore caps CP rank at 4. Rank 4 across six axes is an extremely restrictive model for these learned expert matrices.

This is a parameter-count trap: a tiny factor set can look spectacular in storage accounting while representing almost none of the original operator.

## Decision

Do **not** use this rank-4 CP configuration as an inference representation. Keep it as a negative-control result and a warning in the selector.

The next experiments should:

1. Improve the three-axis factorization so it maximizes the smallest axis and supports the highest valid CP rank.
2. Test the maximum supported rank and inspect error-versus-rank curves rather than reporting one compression point.
3. Compare six-axis CP against the 4D MCLP shared-basis representation on the same real matrices.
4. Test base-plus-residual hybrids and charge every residual byte and operation.
5. Replace Gaussian probes with real hidden states captured from TinyMoE inference before making output-quality claims.
6. Keep dense fallback mandatory whenever a candidate misses its numerical contract.

## Reproduction

The workflow downloads the checkpoint and runs:

```bash
python analyze_real_moe_checkpoint.py --checkpoint model.safetensors --layer 0 --projection w1 --max-experts 2 --rank 4 --iterations 30 --batch 16 --repeats 7
python analyze_real_moe_checkpoint.py --checkpoint model.safetensors --layer 0 --projection w2 --max-experts 2 --rank 4 --iterations 30 --batch 16 --repeats 7
python analyze_real_moe_checkpoint.py --checkpoint model.safetensors --layer 0 --projection w3 --max-experts 2 --rank 4 --iterations 30 --batch 16 --repeats 7
```

No language-model quality, perplexity preservation, or acceleration claim is made by this experiment.
