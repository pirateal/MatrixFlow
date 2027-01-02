# MatrixFlow Projection Intelligence — PIL-004 Results

**Final corrected Hypercluster validation:** [GitHub Actions run #53264056441](https://github.com/pirateal/MatrixFlow/actions/runs/53264056441) — four CPU workers and aggregation all passed.

**Branch:** \`matrixflow-projection-conflict-pil004-v1\`  
**Draft PR:** [#597 — Conflict-aware projection graph memory](https://github.com/pirateal/MatrixFlow/pull/597)  
**No merge performed.**

## 1. Hypercluster qualification

| Worker | Platform | Shard | Result |
|---|---|---:|---|
| x86-64 | Ubuntu 24.04 | 0 | PASS |
| x86-64 | Ubuntu 24.04 | 1 | PASS |
| ARM64 | Ubuntu 24.04 ARM | 0 | PASS |
| ARM64 | Ubuntu 24.04 ARM | 1 | PASS |
| Aggregator | Ubuntu 24.04 | — | PASS |

The worker environments used Python 3.12.16 and NumPy 2.2.6. The benchmark was CPU-only; no CUDA, PyTorch or GPU runtime was installed or used.

Two deterministic graph seeds were run on both architectures. The aggregator compared discrete retrieval hits, acceptance decisions, conflict hits/false alarms, partial-query counts and path counts. Both x86-64/ARM64 pairs matched exactly.

The four worker reports are two independent synthetic graph seeds repeated across two architectures, not four independent graph datasets.

## 2. Corrected equal-capacity layouts

A volume assertion now checks that the 2D and 6D layouts contain exactly the same number of complex samples at every graph size:

| Graph entities | Samples per field | 2D layout | 6D layout |
|---:|---:|---:|---:|
| 128 | 4,096 | 64×64 | 4×4×4×4×4×4 |
| 512 | 8,192 | 64×128 | 8×8×4×4×4×2 |
| 2,048 | 16,384 | 128×128 | 8×8×4×4×4×4 |

An earlier PIL-004 attempt used an undersized 6D field for the 512-node case. That comparison was invalid and is superseded. The final run #53264056441 uses the corrected equal-capacity shapes and passed the explicit layout-volume test.

## 3. Conflict-aware retrieval

The normal relation memory superimposes bound subject/relation/target records. A separate projection channel stores a marker for subject/relation keys that have two competing target values. A calibrated correlation threshold detects the marker and allows a caller to treat the key as ambiguous.

| Graph | Layout | Known top-1 | Known coverage | Unknown false accept | Conflict recall | Clean false alarm |
|---:|---|---:|---:|---:|---:|---:|
| 128 | 2D | 100.0% | 100.0% | 0.0% | 100.0% | 10.0% |
| 128 | 6D | 100.0% | 100.0% | 0.0% | 100.0% | 5.0% |
| 512 | 2D | 97.9% | 91.7% | 0.0% | 100.0% | 1.2% |
| 512 | 6D | 95.8% | 85.4% | 4.2% | 100.0% | 2.4% |
| 2,048 | 2D | 47.9% | 72.9% | 47.9% | 100.0% | 0.0% |
| 2,048 | 6D | 41.7% | 50.0% | 14.6% | 100.0% | 0.0% |

### Finding A — The separate conflict channel works in this synthetic test

Across the tested graph sizes and both equal-volume layouts, all injected conflict keys were detected in the held-out conflict sets. Clean-key false alarms fell to zero for the 2,048-node cases.

This is a promising explicit ambiguity signal. It does not choose which competing target is correct; it reports that the key has multiple stored alternatives.

### Finding B — The normal associative field saturates at 2,048 entities

At 128 nodes, known retrieval and all tested two-, three- and four-hop paths were perfect.

At 512 nodes, known retrieval remained 95.8–97.9%. Two-hop paths were 100% exact; three- and four-hop exact-path accuracy was 87.5%.

At 2,048 nodes, known top-1 retrieval fell to 41.7–47.9%, and false acceptance of unknown subjects rose to 14.6–47.9%. The conflict channel can still detect its marker, but the ordinary relation value readout no longer reliably distinguishes the intended target.

This is the key architecture result: conflict detection and value retrieval have different capacity limits.

## 4. Multi-hop composition

Paths are not stored as composite edges. Each relation is retrieved in turn, and the decoded node becomes the subject of the next retrieval.

| Graph | Layout | 2 hops | 3 hops | 4 hops |
|---:|---|---:|---:|---:|
| 128 | 2D | 100.0% | 100.0% | 100.0% |
| 128 | 6D | 100.0% | 100.0% | 100.0% |
| 512 | 2D | 100.0% | 87.5% | 87.5% |
| 512 | 6D | 100.0% | 87.5% | 87.5% |
| 2,048 | 2D | 30.0% | 0.0% | 0.0% |
| 2,048 | 6D | 30.0% | 10.0% | 0.0% |

At the largest graph size, each hop compounds the retrieval problem: even when an intermediate entity is decoded, it often becomes the wrong input to the next query.

## 5. Missing-coordinate retrieval

| Graph | Layout | Dropout | Top-1 accuracy | Coverage | Selective accuracy |
|---:|---|---:|---:|---:|---:|
| 128 | 2D | 25% | 100.0% | 83.3% | 100.0% |
| 128 | 2D | 50% | 95.8% | 62.5% | 100.0% |
| 128 | 6D | 25% | 100.0% | 95.8% | 100.0% |
| 128 | 6D | 50% | 100.0% | 62.5% | 100.0% |
| 512 | 2D | 25% | 87.5% | 70.8% | 94.1% |
| 512 | 2D | 50% | 75.0% | 33.3% | 100.0% |
| 512 | 6D | 25% | 91.7% | 83.3% | 100.0% |
| 512 | 6D | 50% | 66.7% | 41.7% | 100.0% |
| 2,048 | 2D | 25% | 45.8% | 75.0% | 44.4% |
| 2,048 | 2D | 50% | 20.8% | 50.0% | 25.0% |
| 2,048 | 6D | 25% | 16.7% | 20.8% | 60.0% |
| 2,048 | 6D | 50% | 12.5% | 16.7% | 25.0% |

These tests erase coordinates of the subject query. They measure graceful retrieval under missing input, not lossless reconstruction of arbitrary absent source information.

## 6. Memory footprint

All reported arrays are complex64, eight bytes per sample.

| Graph | Relation fields | Conflict channel | Entity codebook |
|---:|---:|---:|---:|
| 128 | 128 KiB | 128 KiB | 8 MiB |
| 512 | 256 KiB | 256 KiB | 64 MiB |
| 2,048 | 512 KiB | 512 KiB | 512 MiB |

The large candidate codebook is the dominant working set at 2,048 nodes: 512 MiB, compared with 512 KiB for the relation fields and 512 KiB for the conflict channel. The current decoder scores against the supplied full entity vocabulary, so candidate scanning and cache pressure are likely significant contributors to the observed runtime and scaling limit.

The 2D/6D layout comparisons use equal sample counts and therefore equal relation-field byte counts. This test does not establish a general advantage for one tensor rank.

## 7. Conclusions

1. A separate marker channel can reliably flag injected ambiguity in this synthetic graph task.
2. A single superposed local relation field works well at 128 nodes and remains useful at 512 nodes under the tested memory budget.
3. At 2,048 nodes, ordinary target retrieval and multi-hop composition collapse despite the conflict channel remaining accurate.
4. Equal-capacity 2D and 6D results at 512 nodes are close; the earlier apparent 6D collapse was caused by a mismatched field size and is not a valid result.
5. The candidate codebook grows to 512 MiB at 2,048 nodes and dominates the measured memory footprint. The readout architecture needs to become hierarchical or partition-aware.

## 8. Next recommendation — PIL-005 hierarchical projection tiles

The next experiment should test a coarse-to-fine projection architecture:

- Partition the entity graph into local clusters.
- Build a compact coarse projection/router that chooses a small set of candidate clusters.
- Store relations in local projection fields rather than one global superposition.
- Use a local conflict channel within each cluster.
- Retrieve by coarse routing, followed by local candidate scoring.
- Compare 8, 16, 32 and 64 clusters at equal total memory budgets.
- Measure router recall, final target recall, 2/3/4-hop path accuracy, false acceptance, end-to-end latency, and bytes read from each tier.
- Compare local single-field, hierarchical projection and a conventional sparse lookup baseline.

A particularly important next question is whether hierarchical projections preserve useful multi-hop retrieval while reducing the candidate scan from the full 2,048-entity codebook to a small local subset. This is a more promising direction than merely increasing tensor rank.

## Artifacts

- [Final corrected PIL-004 Hypercluster run #53264056441](https://github.com/pirateal/MatrixFlow/actions/runs/53264056441)
- [PIL-004 source and workflow branch](https://github.com/pirateal/MatrixFlow/tree/matrixflow-projection-conflict-pil004-v1)
- [Draft PR #597](https://github.com/pirateal/MatrixFlow/pull/597)
