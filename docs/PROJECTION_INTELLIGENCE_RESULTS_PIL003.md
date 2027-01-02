# MatrixFlow Projection Intelligence — PIL-003 Results

**Successful Hypercluster run:** [GitHub Actions #53258658211](https://github.com/pirateal/MatrixFlow/actions/runs/53258658211)  
**Earlier homogeneous-local control:** [GitHub Actions #53258366934](https://github.com/pirateal/MatrixFlow/actions/runs/53258366934)

All four CPU worker jobs (two x86-64, two ARM64) and the aggregator passed in the final run. The aggregator reports exact agreement in discrete outcomes across the paired architecture runs.

## What was tested

- 1,024 and 4,096 complex samples.
- 2D, 3D, 4D and 6D layouts with equal sample counts at each size.
- Global phase-coded relation binding.
- Homogeneous three-tap local coupling along one selected tensor axis.
- Spatially heterogeneous local feedback: per-cell complex neighbour masks, two local coupling iterations, and a phase-manifold projection after each iteration.
- 64 named synthetic entities plus 32 distractor candidates.
- 128 base facts over 32 subjects and four relation families, with additional contradictory targets for a subset.
- Missing relation queries for 32 entities that have no stored subject relation.
- Query noise at sigma 0.10 and 0.25.
- A confidence/abstention rule with score and top-1/top-2 margin floors calibrated from alternating clean-known queries.

The decoder is supplied with the candidate vocabulary. This is closed-vocabulary synthetic retrieval, not open-world language reasoning.

## Main result: homogeneous local coupling was too weak

The simple homogeneous three-tap local operator performed poorly:

- 1,024 samples: only about 16–21% clean top-1 retrieval.
- 4,096 samples: about 11–20% clean top-1 retrieval.

The diagnosis is that the relation-specific filters were too similar to the identity transform. Different relation types for the same subject therefore created highly correlated keys and collided in the superposed associative memory.

This was a useful negative result: locality by itself did not produce a better representation.

## Iterated heterogeneous local feedback

The second local method uses spatially varying neighbour masks. It couples each cell only to its two immediate neighbours along a selected tensor axis, then projects the result back onto a unit-magnitude Fourier-spectrum manifold. Two such local interaction/projection steps form the feedback operator.

### Clean known relation retrieval

| Samples | Layout | Global phase | Local feedback |
|---:|---|---:|---:|
| 1,024 | 2D | 51.8% | 51.8% |
| 1,024 | 3D | 51.8% | 57.1% |
| 1,024 | 4D | 51.8% | 50.0% |
| 1,024 | 6D | 51.8% | 51.8% |
| 4,096 | 2D | 82.1% | 83.9% |
| 4,096 | 3D | 82.1% | 82.1% |
| 4,096 | 4D | 82.1% | 78.6% |
| 4,096 | 6D | 82.1% | 75.0% |

At 4,096 samples, 2D and 3D local feedback matched or slightly exceeded the global phase baseline. 4D and 6D did not. This does not establish a universal topology advantage.

### Unknown-query rejection

At 4,096 samples:

| Layout | Global phase rejection | Local feedback rejection |
|---|---:|---:|
| 2D | 53.1% | 90.6% |
| 3D | 53.1% | 96.9% |
| 4D | 53.1% | 93.8% |
| 6D | 53.1% | 93.8% |

The local-feedback keys made the unknown synthetic queries easier to reject under the calibrated score/margin rule. This is the most promising result from this experiment.

### Contradictory-query rejection

The outcome was mixed. At 4,096 samples, local-feedback rejection ranged from 0% to 25%, while the global baseline rejected 37.5% of the contradictory queries. Thus the improved unknown rejection did **not** translate into reliable contradiction detection.

The confidence rule is still a small-sample calibration experiment: the clean set is split by alternating entries, with a 5th-percentile threshold. It needs more independent datasets and calibration before it can be treated as dependable.

### Noisy queries

For 4,096-sample 2D feedback, at noise sigma 0.25:

- Clean-query accuracy before abstention: 83.9%.
- Noisy-query accuracy before abstention: 80.4%.
- Noisy-query coverage: 83.9%.
- Accuracy among accepted noisy queries: 85.1%.

The comparable global baseline was 78.6% accuracy before abstention, 76.8% coverage and 77.9% accepted accuracy.

Results varied by topology. In particular, 6D feedback was weaker under noise than global phase binding.

## Storage and compute trade-offs

The local-feedback method is not free.

At 4,096 samples:
- Association field: 32 KiB.
- Entity candidate codebook: 3 MiB.
- Relation-specific local feedback masks: 256 KiB.

The masks are 8 times the association-field size. A later design should generate or compress local coupling masks more efficiently, for example from compact seeds or a smaller structured kernel bank.

The reported runner elapsed time was approximately 16 seconds on average for the 4,096-sample shard, compared with approximately 6 seconds for the 1,024-sample shard. These are overall worker times for the full sweep, not per-method timings.

## What PIL-003 establishes

1. A homogeneous local filter can be a poor relation code because different relations remain too correlated.
2. Spatially heterogeneous local coupling followed by iterative phase projection can restore useful relation separation.
3. In this synthetic dataset, the feedback operator improved rejection of missing/unknown relations at 4,096 samples while maintaining similar clean retrieval for 2D and 3D.
4. It did not reliably identify contradictory facts; ambiguity handling remains unsolved.
5. The feedback masks consume meaningful memory, so the representation needs a compact or generated coupling mechanism.
6. x86-64 and ARM64 agreed on all discrete retrieval outcomes in the final Hypercluster run.

This is evidence for a useful numerical experiment, not for a physical photonic computer, general intelligence, or autonomous reasoning.

## Next gate: PIL-004

The next experiments should focus on learning and calibration rather than increasing tensor rank:

- Learn local coupling strengths from retrieval feedback using a training/validation split.
- Test whether the system can improve its own relation separation without memorising query answers.
- Replace per-cell masks with compact seeded or factorised coupling fields.
- Build larger contradictory and missing-fact datasets with multiple random seeds.
- Calibrate abstention on one dataset and evaluate it on entirely different unseen datasets.
- Measure whether 2D/3D local feedback retains its advantage when total memory bytes and compute are held equal.

## Artifacts

- [PIL-003 final aggregate report and raw worker reports](https://github.com/pirateal/MatrixFlow/actions/runs/53258658211)
- [PIL-003 workflow](../../.github/workflows/matrixflow-projection-structure.yml)
