# MatrixFlow Projection Intelligence — PIL-004 Factorised Local Feedback

**Successful Hypercluster run:** [GitHub Actions #53258982472](https://github.com/pirateal/MatrixFlow/actions/runs/53258982472)

Four CPU worker jobs and the aggregation job passed. Paired x86-64 and ARM64 discrete retrieval outcomes matched.

## Research question

Can the spatially heterogeneous local-feedback operator from PIL-003 keep useful relation separation while storing its coupling field more compactly?

PIL-003 stored two full complex masks per relation. This PIL-004 variant represents each mask as a product of one-dimensional complex phase vectors, one vector per tensor axis. The full mask is expanded only while a local interaction step is evaluated.

The model remains a CPU numerical experiment inspired by phase-coded/coherent computation. It is not physical photonics.

## Tested methods

- **global_phase:** global circular-convolution relation binding.
- **axis_local:** homogeneous three-tap local relation filter.
- **axis_local_feedback:** two feedback iterations using full per-cell complex neighbour masks, with phase-manifold projection after each iteration.
- **axis_local_factorized:** the same two-step local feedback structure, but neighbour masks are rank-1 products of per-axis phase vectors.

Each of the 2D, 3D, 4D and 6D layouts contained the same number of complex samples for a given field-size shard. The benchmark retained the PIL-003 dataset: synthetic relation families, distractor entities, contradictory pairs, missing relation queries and noisy queries.

## Persistent coupling-mask storage at 4,096 samples

| Layout | Full heterogeneous masks | Factorised vectors | Reduction |
|---|---:|---:|---:|
| 2D | 262,144 B | 8,192 B | 32× |
| 3D | 262,144 B | 3,072 B | 85.3× |
| 4D | 262,144 B | 2,048 B | 128× |
| 6D | 262,144 B | 1,536 B | 170.7× |

The association field itself is 32 KiB at 4,096 samples. Factorised 2D coupling state is therefore one quarter of the association field; 6D coupling state is only 1.5 KiB.

**Important qualification:** this is persistent parameter/storage compression. The current implementation expands the factorised vectors into full-size temporary masks while computing a feedback step. It has not yet proved the same reduction in peak working memory or cache traffic.

## Clean relation retrieval at 4,096 samples

| Layout | Global phase | Full-mask feedback | Factorised feedback |
|---|---:|---:|---:|
| 2D | 82.1% | 83.9% | 78.6% |
| 3D | 82.1% | 82.1% | 71.4% |
| 4D | 82.1% | 78.6% | 80.4% |
| 6D | 82.1% | 75.0% | 78.6% |

Factorisation did not preserve the same raw clean recall in every topology. It did, however, remain useful in all tested layouts, and the 4D result slightly exceeded the full-mask local-feedback result while using 128 times less persistent coupling state.

## Confidence and unknown-query rejection at 4,096 samples

| Layout | Method | Clean coverage | Accepted clean accuracy | Unknown-query rejection | Contradiction rejection |
|---|---|---:|---:|---:|---:|
| 2D | Global | 71.4% | 77.5% | 53.1% | 37.5% |
| 2D | Full-mask feedback | 91.1% | 86.3% | 90.6% | 12.5% |
| 2D | Factorised feedback | 82.1% | 87.0% | 93.8% | 18.8% |
| 3D | Global | 71.4% | 77.5% | 53.1% | 37.5% |
| 3D | Full-mask feedback | 82.1% | 84.8% | 96.9% | 25.0% |
| 3D | Factorised feedback | 87.5% | 73.5% | 89.8% | 0.0% |
| 4D | Global | 71.4% | 77.5% | 53.1% | 37.5% |
| 4D | Full-mask feedback | 75.0% | 81.0% | 93.8% | 18.8% |
| 4D | Factorised feedback | 89.3% | 84.0% | 92.2% | 18.8% |
| 6D | Global | 71.4% | 77.5% | 53.1% | 37.5% |
| 6D | Full-mask feedback | 87.5% | 79.6% | 93.8% | 0.0% |
| 6D | Factorised feedback | 92.9% | 78.8% | 93.0% | 6.2% |

The 2D and 4D factorised forms are the most encouraging trade-offs in this run. The 3D version has lower accepted accuracy, despite higher coverage. Contradiction rejection remains weak and inconsistent for all feedback variants.

## Noisy queries

At 4,096 samples in 2D, factorised feedback produced:

- Noise sigma 0.10: 83.0% retrieval accuracy before abstention, 85.7% coverage and 82.3% accepted accuracy.
- Noise sigma 0.25: 79.5% retrieval accuracy before abstention, 79.5% coverage and 82.0% accepted accuracy.

At 4,096 samples in 4D, factorised feedback produced 78.6% accuracy before abstention at sigma 0.10 and 76.8% at sigma 0.25. Other topologies varied; factorisation is not a universal noise-improvement technique.

## Interpretation

1. Factorised per-axis masks substantially reduce persistent coupling-state storage.
2. Retrieval remains viable, but factorisation changes the relation geometry and can reduce raw recall in some layouts.
3. The 2D and 4D variants offer promising memory/accuracy trade-offs in this synthetic benchmark.
4. Contradiction rejection is still insufficient for a trustworthy decision system.
5. The current full-size temporary-mask expansion means the next optimization must make mask application tile-local and avoid materialising full masks.
6. x86-64 and ARM64 agreed on all discrete results in the Hypercluster aggregation.

These are closed-vocabulary synthetic retrieval results. They do not establish open-ended reasoning, general intelligence, or a photonic hardware advantage.

## Next gate: PIL-005 cache-local tiled projection

The next experiment should apply factorised masks directly inside a tiled kernel instead of expanding them into full-size arrays.

Planned comparisons:

- Tile sizes 16, 32, 64 and 128.
- 2D and 4D factorised feedback as the leading candidates.
- Direct broadcast/mask expansion versus fused tile-local coefficient generation.
- Persistent bytes, peak temporary bytes, cache/working-set estimates, throughput and exact retrieval parity.
- Re-run unknown and contradictory query evaluation after the tiled implementation.

## Artifacts

- [PIL-004 Hypercluster run and aggregate artifact](https://github.com/pirateal/MatrixFlow/actions/runs/53258982472)
- [PIL-004 workflow](../../.github/workflows/matrixflow-projection-factorized.yml)
