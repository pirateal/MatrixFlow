# MatrixFlow Projection Intelligence — PIL-008 Block-Local Projection Results

**Successful Hypercluster run:** [GitHub Actions #53260737219](https://github.com/pirateal/MatrixFlow/actions/runs/53260737219)

Four CPU workers and the aggregation job passed. Two x86-64 and two ARM64 runners executed the same deterministic task per architecture pair; the aggregator found exact agreement in discrete retrieval outcomes.

## Research question

Can the global Fourier phase projection be replaced with independent transforms inside spatial blocks, so information binding, unbinding and phase projection become block-local?

PIL-008 compares:
- a global transform control;
- independent block-local circular-convolution binding and unbinding;
- block-local feedback in which two local neighbour-coupling passes are followed by phase projection within each block.

The task uses synthetic relation facts, known entities, distractor candidates, deliberately contradictory subject/relation pairs, missing relations and noisy queries. The decoder is given the 96-candidate entity vocabulary, so this is closed-vocabulary retrieval, not open-world semantic reasoning.

## Best observed retrieval configurations

All field layouts contain 4,096 complex samples.

| Layout | Block shape | Clean top-1 accuracy | Accepted clean accuracy | Missing-relation rejection | Contradiction rejection |
|---|---|---:|---:|---:|---:|
| 2D | 16×16 | 92.9% | 97.9% | 100.0% | 25.0% |
| 4D | 4×4×4×4 | 89.3% | 92.6% | 97.7% | 6.2% |

The corresponding global controls were:
- 2D global: 82.1% clean accuracy, 84.6% accepted accuracy, 75.8% missing rejection and 12.5% contradiction rejection.
- 4D global: 80.4% clean accuracy, 82.2% accepted accuracy, 95.3% missing rejection and 37.5% contradiction rejection.

The 2D 16×16 block configuration is the strongest observed point in this run. The 4D 4×4×4×4 result also improves clean retrieval and missing-fact rejection, but it does not improve contradiction handling.

## Noisy-query behaviour

### 2D, 16×16 blocks

| Noise sigma | Accuracy before abstention | Coverage | Accepted accuracy |
|---:|---:|---:|---:|
| 0.10 | 92.9% | 85.7% | 99.0% |
| 0.25 | 92.9% | 80.4% | 95.6% |

### 4D, 4×4×4×4 blocks

| Noise sigma | Accuracy before abstention | Coverage | Accepted accuracy |
|---:|---:|---:|---:|
| 0.10 | 90.2% | 90.2% | 92.1% |
| 0.25 | 88.4% | 88.4% | 89.9% |

The 2D block-local result is the strongest noise result in this specific synthetic task. It needs independent seeds and unseen relation structures before it should be treated as generalisable.

## Block-size effects

### 2D

| Block shape | Block count | Clean accuracy | Accepted accuracy | Projection time |
|---|---:|---:|---:|---:|
| 4×4 | 256 | 82.1% | 84.6% | 0.317 ms |
| 8×8 | 64 | 87.5% | 91.7% | 0.293 ms |
| 16×16 | 16 | 92.9% | 97.9% | 0.282 ms |
| 32×32 | 4 | 87.5% | 93.6% | 0.287 ms |
| 64×64 (global control) | 1 | 82.1% | 84.6% | 0.251 ms |

### 4D

| Block shape | Block count | Clean accuracy | Accepted accuracy | Projection time |
|---|---:|---:|---:|---:|
| 2×2×2×2 | 256 | 82.1% | 90.2% | 0.833 ms |
| 4×4×4×4 | 16 | 89.3% | 92.6% | 0.601 ms |
| 8×8×8×8 (global control) | 1 | 80.4% | 82.2% | 0.496 ms |

Block-local projection time is not lower than the global transform in these tests. More blocks can add gather/reshape and transform overhead. The result is about changing the information operator to improve relation separation, not demonstrating a speed advantage.

## What this establishes

1. Block FFT round-trip, full-block/global equivalence, phase-spectrum projection and single-pair retrieval passed the correctness suite.
2. The same discrete retrieval outcomes were reproduced on x86-64 and ARM64.
3. Smaller blocks materially change association geometry and can improve clean retrieval, accepted accuracy and missing-relation rejection.
4. The best 2D 16×16 result retained strong accuracy under the tested noisy cues.
5. Contradictory facts remain difficult: even the best block configuration rejected only 25% of contradictory queries in 2D and 6.2% in 4D.
6. The isolated block projection did not outperform the global FFT in timing at this field size.

These are numerical CPU experiments inspired by coherent/photonic transforms. They are not physical optical experiments or evidence of general intelligence.

## Next gate: PIL-009 independent-seed and contradiction calibration

The next experiment should test whether the 2D 16×16 and 4D 4×4×4×4 results survive new random relation graphs:

- Use multiple independent dataset seeds rather than one.
- Calibrate confidence thresholds on some seeds and evaluate on different unseen seeds.
- Add more contradiction structures: two targets, three targets and near-colliding entities.
- Compare block-local and global transforms at matched field size and candidate vocabulary.
- Report mean, standard deviation and worst-case retrieval and rejection rates.
- Test whether an explicit multi-target ambiguity detector improves contradiction rejection without simply abstaining on most clean queries.

## Artifacts

- [PIL-008 Hypercluster run and aggregate artifact](https://github.com/pirateal/MatrixFlow/actions/runs/53260737219)
- [PIL-008 workflow](../../.github/workflows/matrixflow-projection-block-local.yml)
