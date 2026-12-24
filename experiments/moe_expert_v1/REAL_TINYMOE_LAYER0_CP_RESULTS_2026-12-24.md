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


## Follow-up: balanced axes and maximum rank 6

The first result exposed an avoidable geometry problem: the greedy factorizer produced a length-4 axis for the 384-wide dimension. The factorizer was changed to search divisor triples and maximize the smallest axis. The 384 dimension now maps to 8 x 8 x 6, allowing rank 6. The 768 dimension maps to 12 x 8 x 8.

The rank-6, 40-iteration rerun completed successfully in [workflow run 51535896515](https://github.com/pirateal/MatrixFlow/actions/runs/51535896515).

| Projection | CP rank | Factor bytes | Storage ratio | Weight relative error | Random-probe output error | Dense median | CP median |
|---|---:|---:|---:|---:|---:|---:|---:|
| w1 | 6 | 1,200 | 983.0x | 0.99869–0.99882 | 0.99730–0.99873 | 0.128–0.131 ms | 0.321–0.335 ms |
| w2 | 6 | 1,200 | 983.0x | 0.99860–0.99882 | 0.99937–0.99942 | 0.113–0.122 ms | 0.323–0.327 ms |
| w3 | 6 | 1,200 | 983.0x | 0.99871–0.99880 | 0.99887–0.99905 | 0.125–0.138 ms | 0.328–0.346 ms |

Increasing from rank 4 to the maximum valid rank 6 only improves reconstruction marginally. Weight error remains approximately 99.9%, and CP projection is about 2.5–2.8x slower than dense in this reference. The conclusion is now stronger: **this six-axis CP tensorization is not a useful low-rank representation for these real expert matrices at the tested ranks.** The rank-4 issue was not the only problem.

Decision: retain six-axis CP as a measured candidate family, but reject this geometry/rank configuration for inference. Shift effort to the 4D shared-basis MCLP and structured residual methods, which can use larger local ranks and preserve information outside their shared subspaces.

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
