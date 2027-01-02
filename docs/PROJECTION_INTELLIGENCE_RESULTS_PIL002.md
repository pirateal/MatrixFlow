# MatrixFlow Projection Intelligence — PIL-002 Results

**Validation:** [GitHub Actions run #53257867406](https://github.com/pirateal/MatrixFlow/actions/runs/53257867406) — four CPU worker jobs and aggregation job passed.

**Branch:** \`matrixflow-projection-intelligence-v1\`

## Hypercluster execution

| Worker | Runner | Shard | Result |
|---|---|---:|---|
| x86-64 0 | Ubuntu 24.04 | 0 | PASS |
| x86-64 1 | Ubuntu 24.04 | 1 | PASS |
| ARM64 0 | Ubuntu 24.04 ARM | 0 | PASS |
| ARM64 1 | Ubuntu 24.04 ARM | 1 | PASS |
| Aggregator | Ubuntu 24.04 | — | PASS |

All four workers passed the PIL-002 tests and executed their assigned parameter sweep. Each architecture ran the same deterministic seed for each shard. The aggregator compared all 128 discrete recall configurations per shard pair; x86-64 and ARM64 results matched exactly for both shard pairs.

## Experimental grid

The field sizes were 256, 1,024, 4,096 and 16,384 complex samples. Each size was factorized into equal-volume 2D, 3D, 4D and 6D shapes.

Four spectral phase encodings were compared:

- 2-bit: 4 discrete phase levels.
- 4-bit: 16 discrete phase levels.
- 8-bit: 256 discrete phase levels.
- Full: unquantized float phase before complex64 field storage.

Each encoding was tested at 8, 16, 32 and 64 stored key/value pairs.

**Important storage qualification:** the phase levels are quantized during code generation, but the resulting fields, codebooks and stored trace are NumPy complex64 arrays. This test does not pack data into 2-bit, 4-bit or 8-bit storage and does not establish FP4/FP8 compression.

## Aggregate recall results

Accuracy is aggregated across all four topologies and both architectures (128 queries per cell).

| Field samples | Phase levels | 8 records | 16 records | 32 records | 64 records |
|---:|---|---:|---:|---:|---:|
| 256 | 2-bit | 100% | 100% | 89.8% | 48.0% |
| 256 | 4-bit | 100% | 100% | 93.0% | 49.6% |
| 256 | 8-bit | 100% | 100% | 95.3% | 46.1% |
| 256 | Full | 100% | 100% | 91.4% | 47.3% |
| 1,024 | 2-bit | 100% | 100% | 100% | 99.6% |
| 1,024 | 4-bit | 100% | 100% | 100% | 98.8% |
| 1,024 | 8-bit | 100% | 100% | 100% | 99.6% |
| 1,024 | Full | 100% | 100% | 100% | 99.6% |
| 4,096 | 2-bit | 100% | 100% | 100% | 100% |
| 4,096 | 4-bit | 100% | 100% | 100% | 100% |
| 4,096 | 8-bit | 100% | 100% | 100% | 100% |
| 4,096 | Full | 100% | 100% | 100% | 100% |
| 16,384 | 2-bit | 100% | 100% | 100% | 100% |
| 16,384 | 4-bit | 100% | 100% | 100% | 100% |
| 16,384 | 8-bit | 100% | 100% | 100% | 100% |
| 16,384 | Full | 100% | 100% | 100% | 100% |

The compact 256-element trace begins suffering cross-talk above 16 records. At 1,024 elements the result is already about 99% at 64 records. At 4,096 and 16,384 elements all tested encodings retrieved all test records at every tested load.

The larger fields cost more storage and computation. The 100% figures are top-1 recall on the supplied synthetic candidate codebook, not semantic reasoning or open-set identification.

## Tensor topology comparison

At equal sample count the topology labels do not provide extra information capacity. For 16,384 samples, 64 records and 8-bit phase levels:

| Layout | Exact-cue recall | Mean build time | Mean query time | Association field |
|---|---:|---:|---:|---:|
| 2D, 128×128 | 100% | 93.7 ms | 26.6 ms | 128 KiB |
| 3D, 32×16×32 | 100% | 105.0 ms | 33.5 ms | 128 KiB |
| 4D, 8×8×8×8×4 | 100% | 170.2 ms | 65.7 ms | 128 KiB |
| 6D, 8×8×4×4×4×4 | 100% | 241.0 ms | 100.7 ms | 128 KiB |

For this NumPy FFT implementation, 6D took about 3.8 times as long as 2D for retrieval at the same element count and load, with no recall gain. This is evidence against assuming that higher tensor rank automatically provides better computation. A topology advantage would need a different, carefully designed interaction or locality structure.

## Storage accounting

The association trace stores one complex64 value per field sample: 8 bytes per sample.

- 256 samples: 2 KiB association trace.
- 1,024 samples: 8 KiB association trace.
- 4,096 samples: 32 KiB association trace.
- 16,384 samples: 128 KiB association trace.

At 16,384 samples and 64 records, the key and value codebooks together account for 16 MiB, in addition to the 128 KiB association trace. Codebook and trace memory are reported separately so the compact trace does not obscure total working-set cost.

## Conclusions

1. Increasing field size has a much larger effect on recall than increasing phase-level precision in this synthetic workload.
2. A 1,024-sample field is a promising next operating point for 64 relations; a 4,096-sample field gives margin in this test.
3. The 256-sample field has a clear capacity limit from superposition cross-talk.
4. 2-bit spectral phase levels retained high recall once field size increased, but this is not evidence of packed 2-bit storage.
5. Higher tensor rank increased runtime in the current FFT implementation; no advantage for 6D was observed.
6. x86-64 and ARM64 returned identical discrete recall outcomes for all compared shard configurations.

## Next experiment proposal: PIL-003

The next useful question is whether a more structured projection—not just random phase codes—can improve useful information capacity.

Proposed tests:

- Replace global random phase codes with axis-specific and neighbourhood-local codes.
- Compare global convolution with separable per-axis transforms and local coupling.
- Store semantic relation families with controlled overlap and distractors.
- Test missing cues, contradictory facts and noisy input.
- Add an abstain threshold: return no answer when evidence is ambiguous.
- Compare retrieval quality and CPU/cache cost at equal field bytes.
- Only after the software model proves value, define a physical optical mapping with explicit phase mask, propagation and detector operations.

## Artifacts

- [Aggregate JSON and Markdown artifact](https://github.com/pirateal/MatrixFlow/actions/runs/53257867406)
- [PIL-002 workflow](../../.github/workflows/matrixflow-projection-capacity.yml)
