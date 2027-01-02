# MatrixFlow Projection Intelligence — PIL-001 results

**Validation:** [GitHub Actions run #53257137610](https://github.com/pirateal/MatrixFlow/actions/runs/53257137610) — all four CPU workers and the aggregation job passed.

**Branch:** \`matrixflow-projection-intelligence-v1\`  
**Run commit:** \`ba1337d1c508b4e46c3cccae8e18d8b8d141241e\`

## Hypercluster execution

| Worker | Architecture | Shard | Result |
|---|---|---:|---|
| Ubuntu 24.04 | x86-64 | 0 | PASS |
| Ubuntu 24.04 | x86-64 | 1 | PASS |
| Ubuntu 24.04 ARM | ARM64 | 0 | PASS |
| Ubuntu 24.04 ARM | ARM64 | 1 | PASS |
| Aggregator | x86-64 | — | PASS |

All workers used Python 3.12.16 and NumPy 2.2.6. The workflow used CPU-only NumPy and did not install or invoke CUDA, PyTorch or GPU libraries.

The worker kernels reported approximately 2.53–3.83 seconds on x86-64 and 2.43 seconds on ARM64 for these small fixed workloads. These are single-run measurements, not a controlled hardware performance comparison.

The aggregator compared discrete retrieval outcomes for matching shard seeds across x86-64 and ARM64. Both pairs agreed exactly. This is agreement of hit counts and pass/fail outcomes, not bitwise identity of all floating-point fields or timings.

## Association recall and storage

All tensor topologies contain 256 complex samples:

| Topology | Shape | 8 records | 16 records | 32 records | 64 records |
|---|---|---:|---:|---:|---:|
| 2D | 16×16 | 100.0% | 100.0% | 96.9% | 46.1% |
| 3D | 8×8×4 | 100.0% | 100.0% | 93.8% | 48.4% |
| 4D | 4×4×4×4 | 100.0% | 100.0% | 89.1% | 44.5% |
| 6D | 4×4×2×2×2×2 | 100.0% | 100.0% | 93.8% | 45.3% |

At this fixed sample count, the superposed complex field uses 4,096 bytes for the association trace. The dense outer-product matrix uses 1,048,576 bytes, or 256 times as much association-core storage.

The dense matrix returned 100% exact-cue top-1 recall at every tested load. The compact superposed field was perfect at 8 and 16 records, began showing cross-talk at 32 records, and degraded substantially at 64 records. The memory saving is real, but it is paid for with lower capacity/recall at higher load.

This is not a strict equal-memory comparison: the dense matrix stores a much richer \(D\times D\) association, while both readout methods share the same candidate codebook, which is not included in the association-core byte count.

## Noisy-query projection

Projecting a noisy query onto the unit-magnitude Fourier-spectrum manifold sometimes improved retrieval and sometimes made it worse.

Examples:
- 2D, 32 records, noise sigma 0.25: phase-field recall changed from 93.8% to 96.9%.
- 2D, 32 records, noise sigma 0.50: 82.8% to 87.5%.
- 2D, 64 records, noise sigma 0.25: 48.4% to 42.2%.
- 4D, 32 records, noise sigma 0.50: 85.9% to 92.2%.

The projection is therefore not a general denoiser. Its effect depends on memory load, topology and noise.

## Two-hop relational feedback

The relational test bundled 16 facts representing eight two-hop chains, plus distractor entities. The first decoded entity was fed back as the subject of the next query.

Across 32 chains per topology (aggregated across four workers):

| Topology | Phase-field hop 1 | Phase-field hop 2 | Dense baseline hop 1 | Dense baseline hop 2 |
|---|---:|---:|---:|---:|
| 2D | 100% | 100% | 100% | 100% |
| 3D | 100% | 100% | 100% | 100% |
| 4D | 100% | 100% | 100% | 100% |
| 6D | 100% | 100% | 100% | 100% |

This validates the small synthetic relation-chain mechanism. It does not establish general reasoning or open-world inference: the candidate entities were supplied to the readout, and the graph was deliberately small and clean.

## What the first run actually establishes

1. The same phase-coded bind/bundle/unbind mechanism executed and passed correctness tests on both x86-64 and ARM64 CPU runners.
2. Its 256-element association field stored the tested relations in 4 KiB, substantially less than the dense matrix baseline.
3. It retrieved correctly at low loads, but suffered superposition cross-talk at higher loads.
4. A decoded output can be reused as the next query in a controlled two-hop chain.
5. The 2D/3D/4D/6D reshapes did not create additional physical capacity. At equal element count they mostly change the tensor factorization; no convincing intrinsic advantage for 6D was demonstrated.

## Next research gates

1. Sweep code length (256, 1,024, 4,096 and 16,384 complex samples) and record load to build recall-versus-bytes capacity curves.
2. Compare phase-only, amplitude/phase and quantized FP8/FP4 encodings at equal bytes.
3. Add axis-specific/local coupling and spatially meaningful projections; the current equal-volume reshapes are not enough to claim a multidimensional advantage.
4. Add missing, noisy, contradictory and distractor facts; measure calibrated abstention as well as top-1 accuracy.
5. Compare cache-local CPU kernels and tiled distributed execution against a single-worker baseline.
6. Keep the optical analogy honest: a future physical experiment must specify optical input encoding, phase masks, propagation, detector, noise and feedback path.

## Artifact

[Download the aggregate JSON and Markdown report from the successful run](https://github.com/pirateal/MatrixFlow/actions/runs/53257137610).

The artifact contains the consolidated per-topology recall, noisy-query and relational-chain metrics.


## Repeat validation

A second complete Hypercluster execution also passed:

- [GitHub Actions run #53257371543](https://github.com/pirateal/MatrixFlow/actions/runs/53257371543)
- Four worker jobs passed: two x86-64 and two ARM64.
- The aggregation job passed.
- The second run produced the same five-artifact set, including the aggregate JSON/Markdown report.

The first run is the source of the detailed tables above; the second run is an independent workflow-level repeat on the corrected feature-branch workflow.
