# MatrixFlow MoE Expert v1 — CPU-only benchmark report

**Date:** 2026-12-20  
**Runtime:** Python 3.13.5, PyTorch 2.10.0+cpu, 4 CPU threads. CUDA was unavailable and CuPy was not installed.

## Scope and limits

Four INT4 packing/execution unit tests passed. The benchmark used deterministic synthetic Gaussian weights with OLMoE-compatible dimensions (hidden 2,048; expert intermediate 1,024). These are not pretrained OLMoE weights. No checkpoint shard was downloaded and no RTX 3060 timing was collected. The results do not establish perplexity or generation speed.

## Storage result

For one expert's gate, up and down weights, signed INT4 with per-row/per-group FP16 scales occupies **3.09375 MiB**, versus **24 MiB FP32** or approximately **12 MiB BF16**. This is 7.76x smaller than FP32 and 3.88x smaller than BF16, including scale metadata.

## Single-token synthetic results

| Projection | FP32 dense (ms) | MatrixFlow tiled (ms) | MatrixFlow groupwise (ms) | Output cosine vs FP32 |
|---|---:|---:|---:|---:|
| Gate | 0.137 | 15.403 | 13.704 | 0.99265 |
| Up | 0.138 | 14.632 | — | 0.99390 |
| Down | 0.153 | 14.579 | 9.471 | 0.99331 |

Combined gate → SiLU → up → down cosine similarity was 0.98001; relative L2 error was 0.20091.

## Group-size trade-off

For a synthetic [1024 × 2048] gate matrix:

| Group size | Packed + scales (MiB) | FP32 size ratio | Weight cosine | Groupwise time (ms) |
|---:|---:|---:|---:|---:|
| 32 | 1.1250 | 7.11x | 0.99537 | 16.944 |
| 64 | 1.0625 | 7.53x | 0.99430 | 18.717 |
| 128 | 1.0313 | 7.76x | 0.99324 | 13.704 |
| 256 | 1.0156 | 7.88x | 0.99215 | 9.471 |

## Prefill batch sweep

With group size 128, dense FP32 / MatrixFlow groupwise times (ms) were: batch 1: 0.204 / 15.456; batch 8: 0.592 / 14.761; batch 32: 0.701 / 14.619; batch 64: 1.138 / 16.274.

## Interpretation

The storage format works. The current portable implementation is not fast: the Python-level group loop and temporary decode dominate, leaving it roughly two orders of magnitude slower than dense FP32 for one-token execution on this CPU. A fused CUDA kernel must read packed nibbles, decode signed values, apply group scale, multiply activations and accumulate without materializing FP32 tiles. Only then can we determine whether reduced memory traffic translates into faster tokens on the RTX 3060.

The next model-quality gate is an actual BF16 OLMoE expert from the published checkpoint, compared using output/logit error and a held-out perplexity test. Synthetic weight results must not be presented as model-quality evidence.
