# PIL-005 — Hierarchical Projection Memory Results

**Hypercluster qualification: PASS** — [GitHub Actions run #53266032385](https://github.com/pirateal/MatrixFlow/actions/runs/53266032385). Four CPU workers (two deterministic seeds on each of x86-64 and ARM64) and the aggregation job passed. The aggregator validated matching discrete outcomes for each paired seed.

## Research question

Can a coarse source-cluster router plus local projection fields reduce candidate scanning and improve retrieval at a fixed projection-field memory budget, while preserving useful multi-hop retrieval?

## Retrieval and scan results

| Entities | Clusters | Flat top-1 | Hierarchical top-1 | Router top-1 | Flat candidates/query | Hierarchical candidates/query | Scan reduction |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 8 | 34.4% | 50.0% | 100.0% | 512.0 | 57.0 | 88.9% |
| 512 | 16 | 37.5% | 62.5% | 100.0% | 512.0 | 29.5 | 94.2% |
| 512 | 32 | 31.2% | 46.9% | 100.0% | 512.0 | 15.0 | 97.1% |
| 512 | 64 | 39.1% | 62.5% | 100.0% | 512.0 | 7.5 | 98.5% |
| 2,048 | 8 | 4.7% | 17.2% | 100.0% | 2,048.0 | 236.0 | 88.5% |
| 2,048 | 16 | 4.7% | 26.6% | 100.0% | 2,048.0 | 114.0 | 94.4% |
| 2,048 | 32 | 10.9% | 51.6% | 100.0% | 2,048.0 | 56.0 | 97.3% |
| 2,048 | 64 | 6.2% | 42.2% | 100.0% | 2,048.0 | 30.0 | 98.5% |

The 2,048-entity / 32-cluster hierarchy gives the best top-1 result at that size. The 64-cluster form minimizes candidate scans, but gives up some retrieval accuracy. At 512 entities, 16 and 64 clusters tie for the strongest top-1 score.

## Median 32-query batch latency

| Entities | Clusters | Flat x86-64 | Hierarchical x86-64 | Flat ARM64 | Hierarchical ARM64 |
|---:|---:|---:|---:|---:|---:|
| 512 | 8 | 8.79 ms | 0.91 ms | 17.58 ms | 1.31 ms |
| 512 | 16 | 8.74 ms | 0.67 ms | 17.50 ms | 0.81 ms |
| 512 | 32 | 8.71 ms | 0.70 ms | 17.70 ms | 0.67 ms |
| 512 | 64 | 8.69 ms | 0.84 ms | 17.97 ms | 0.82 ms |
| 2,048 | 8 | 90.61 ms | 3.93 ms | 155.95 ms | 7.00 ms |
| 2,048 | 16 | 90.14 ms | 1.63 ms | 158.43 ms | 3.01 ms |
| 2,048 | 32 | 90.87 ms | 0.99 ms | 159.54 ms | 1.24 ms |
| 2,048 | 64 | 91.08 ms | 0.93 ms | 157.71 ms | 0.98 ms |

Each worker measured two repeats for a batch of 32 queries (eight source queries per relation). These are observed software-level timings from hosted CPU runners; they are not hardware cache-counter measurements. Do not infer a universal speedup from these numbers.

## Equal projection-field memory budget

The flat projection budget is:

\[
B = 4 \times D \times 8\ \text{bytes}
\]

where \(D\) is the per-entity complex64 code dimension. The hierarchical architecture charges local fields, cluster router prototypes, a one-byte-per-entity cluster directory, and a 12-byte-per-cross-cluster-edge escape index against the same \(B\).

| Entities | Clusters | Flat budget | Local fields | Router | Directory | Escape index | Hierarchical total | Slack |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 8 | 98,304 B | 94,208 B | 1,024 B | 512 B | 2,400 B | 98,144 B | 160 B |
| 512 | 16 | 98,304 B | 93,184 B | 2,048 B | 512 B | 2,400 B | 98,144 B | 160 B |
| 512 | 32 | 98,304 B | 91,136 B | 4,096 B | 512 B | 2,400 B | 98,144 B | 160 B |
| 512 | 64 | 98,304 B | 86,016 B | 8,192 B | 512 B | 2,400 B | 97,120 B | 1,184 B |
| 2,048 | 8 | 196,608 B | 183,552 B | 1,024 B | 2,048 B | 9,792 B | 196,416 B | 192 B |
| 2,048 | 16 | 196,608 B | 182,272 B | 2,048 B | 2,048 B | 9,792 B | 196,160 B | 448 B |
| 2,048 | 32 | 196,608 B | 180,224 B | 4,096 B | 2,048 B | 9,792 B | 196,160 B | 448 B |
| 2,048 | 64 | 196,608 B | 176,128 B | 8,192 B | 2,048 B | 9,792 B | 196,160 B | 448 B |

The shared entity codebook is **12,648,448 bytes** for 512 entities and **100,925,440 bytes** for 2,048 entities. It is common to the flat and hierarchical implementations and is reported separately from the field budget. It dominates the full representation footprint, so this result demonstrates equal-budget comparison of the projection fields, not a tiny total system-memory footprint.

## Exact integer relation-table baseline

A direct array containing one int32 target per entity/relation pair was also measured as a separate exact-lookup baseline:

| Entities | Table bytes | Exact top-1 | x86-64 batch | ARM64 batch |
|---:|---:|---:|---:|---:|
| 512 | 8,192 B | 100.0% | 0.0032 ms | 0.0030 ms |
| 2,048 | 32,768 B | 100.0% | 0.0032 ms | 0.0033 ms |

This direct table is much smaller and faster on this synthetic permutation task. It is a different representation, not a projection field, and was not forced into the projection-field budget. It is an important control: PIL-005 does not show that projection memory beats a conventional exact graph lookup for a graph whose edges are already explicitly indexed.

## Multi-hop exact path results

| Entities | Clusters | Flat 2-hop | Flat 3-hop | Flat 4-hop | Hierarchical 2-hop | Hierarchical 3-hop | Hierarchical 4-hop |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 8 | 12.5% | 0.0% | 0.0% | 43.8% | 18.8% | 12.5% |
| 512 | 16 | 12.5% | 6.2% | 0.0% | 37.5% | 25.0% | 18.8% |
| 512 | 32 | 18.8% | 0.0% | 0.0% | 25.0% | 12.5% | 12.5% |
| 512 | 64 | 12.5% | 12.5% | 6.2% | 25.0% | 25.0% | 18.8% |
| 2,048 | 8 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 2,048 | 16 | 0.0% | 0.0% | 0.0% | 12.5% | 0.0% | 0.0% |
| 2,048 | 32 | 0.0% | 0.0% | 0.0% | 25.0% | 12.5% | 6.2% |
| 2,048 | 64 | 0.0% | 0.0% | 0.0% | 25.0% | 18.8% | 18.8% |

There are eight starting paths per seed, or 16 path starts in the two-seed aggregate for each configuration. The percentages therefore have coarse 6.25-point steps and should be treated as a pilot signal, not a statistically strong path benchmark. Hierarchical retrieval improves several 2-, 3- and 4-hop results over the flat projection baseline, but absolute path accuracy remains low.

## Router interpretation

The router reports 100% top-1 for this run, including with complex Gaussian query noise at sigma 0.10. This is an explicit cluster-signature test: an entity's query prefix contains the stored prototype for its assigned cluster. The router is therefore validating that the stored query signature selects its associated cluster; it is **not** learning clusters from raw entity semantics or discovering them from an unlabelled graph. This is deliberate metadata-assisted routing, and must not be presented as a learned-clustering result.

## Architecture and limitations

- This is a hybrid hierarchy. Intra-cluster edges are retrieved from relation-specific local projection fields. Cross-cluster edges are returned through an exact sorted escape index keyed by source and relation.
- The escape index is not free metadata: its bytes are charged against the same projection-field budget and reduce the local field dimensions.
- Candidate scans and bytes-accessed figures are analytical estimates. No L1/L2/L3 performance counters or physical cache traffic were collected.
- The entity codebook is shared by both projection methods but large; full end-to-end memory use is materially greater than the local-field budgets above.
- The exact int32 relation table is substantially faster and smaller on this synthetic graph, and provides a useful conventional baseline.
- Synthetic balanced permutation graphs do not demonstrate general reasoning, natural-language inference, open-vocabulary discovery, or a physical photonic-computing advantage.
- All jobs ran on CPU-only Ubuntu x86-64 and ARM64 workers. CUDA/GPU visibility was disabled.
- The aggregator verified matching discrete metrics for both seeds across x86-64 and ARM64. Runtime numbers are architecture-dependent and are not required to match.

## Conclusion and next experiment

PIL-005 supports a narrow conclusion: at the same projection-field memory budget, explicit hierarchical routing can reduce candidate scans by 88.5–98.5% and improve the tested synthetic retrieval accuracy over one flat superposition field. The strongest 2,048-entity setting was 32 clusters; the 64-cluster setting reduced scans further but lost some recall.

The next experiment should remove the router's explicit cluster tag and test whether a query can be routed from a learned or derived coarse projection signature. It should also increase path sample counts and compare a more compact code representation against the large shared entity codebook. The conventional integer relation table should remain in the report as a control.

## Artifacts and source

- [Successful Hypercluster run #53266032385](https://github.com/pirateal/MatrixFlow/actions/runs/53266032385)
- [PIL-005 source and tests](https://github.com/pirateal/MatrixFlow/tree/matrixflow-projection-hierarchical-pil005-isolated-v1/experiments/projection_hierarchical_pil005)
- [PIL-005 method](PROJECTION_HIERARCHICAL_PIL005.md)
- [PIL-005 workflow](../.github/workflows/matrixflow-projection-hierarchical-pil005.yml)
