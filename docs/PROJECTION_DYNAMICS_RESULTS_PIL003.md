# MatrixFlow Projection Dynamics — PIL-003 Results

**Hypercluster validation:** [GitHub Actions run #53262385145](https://github.com/pirateal/MatrixFlow/actions/runs/53262385145) — all four CPU worker jobs and the aggregation job passed.

**Review branch:** \`matrixflow-projection-intelligence-v1\`  
**Draft PR:** [#596 — Structured projection dynamics](https://github.com/pirateal/MatrixFlow/pull/596)  
**No merge performed.**

## 1. Hypercluster validation

| Job | Runner | Shard | Result |
|---|---|---:|---|
| Worker 1 | Ubuntu x86-64 | 0 | PASS |
| Worker 2 | Ubuntu x86-64 | 1 | PASS |
| Worker 3 | Ubuntu ARM64 | 0 | PASS |
| Worker 4 | Ubuntu ARM64 | 1 | PASS |
| Aggregator | Ubuntu x86-64 | — | PASS |

The two deterministic seeds were run once on each architecture. The aggregator compared the paired x86-64 and ARM64 discrete outcomes, including top-1 hits, acceptance decisions, corruption-sweep accuracy/coverage and both feedback-hop hits. Both pairs matched exactly.

There are two independent generated datasets (the two seeds), each repeated on two architectures. The four reports are not four statistically independent samples.

## 2. Experimental question

Does a structured nearest-neighbour coupling operator support better relationship retrieval and iterative feedback than a global FFT circular-convolution operator, while allowing the decoder to abstain on unknown or contradictory inputs?

Both methods used 1,024 complex64 samples per field and were represented as 2D, 3D, 4D and 6D tensors with exactly the same sample count.

### Global FFT coupling

Subject/relation composition and association use multidimensional circular convolution. Retrieval uses conjugate-spectrum correlation.

### Local butterfly coupling

The value field passes through a unitary 2×2 butterfly between adjacent samples, once per tensor axis, and is phase-key modulated. Retrieval reverses the phase modulation and applies the inverse per-axis butterfly transformations.

The local transform is a digital unitary operator inspired by local wave/phase interactions. It is not physical optical propagation.

## 3. Structured facts and evaluation

Each generated entity is a sum of four latent complex feature vectors, so entities can share attributes. The memory contains 48 unique subject/relation/object facts and 16 additional subjects with a second, contradictory object fact. A 32-item object candidate vocabulary is supplied to the decoder.

The evaluation uses disjoint calibration and holdout subsets for:
- known unique facts;
- unknown subjects generated from a separate feature population;
- contradictory subject/relation keys with two stored objects.

The decoder ranks the supplied object candidates by normalized complex correlation. A score threshold and top-two margin threshold are calibrated on the calibration subset. An evaluation query is accepted only when both thresholds pass; otherwise the decoder abstains.

This is open-set rejection against a supplied candidate vocabulary. It is not open-vocabulary generation and does not generate arbitrary novel entities.

Known holdout queries are also tested with feature dropout of 0%, 25% and 50%, and additive complex noise at relative sigma 0, 0.25 and 0.50.

A separate 32-chain, two-relation task feeds the decoded first-hop entity into the second-hop query.

## 4. Main results

The following figures are means across the four worker reports (two independent seeds, repeated on x86-64 and ARM64).

| Topology | Coupling | Known top-1 | Known coverage | Selective accuracy | Unknown false accept | Contradiction abstention | Hop 1 | Hop 2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2D | Global FFT | 91.7% | 64.6% | 100.0% | 0.0% | 68.8% | 60.9% | 40.6% |
| 2D | Local butterfly | 85.4% | 77.1% | 92.0% | 0.0% | 18.8% | 98.4% | 96.9% |
| 3D | Global FFT | 91.7% | 70.8% | 100.0% | 0.0% | 43.8% | 64.1% | 37.5% |
| 3D | Local butterfly | 93.8% | 62.5% | 100.0% | 0.0% | 62.5% | 100.0% | 100.0% |
| 4D | Global FFT | 85.4% | 70.8% | 94.1% | 0.0% | 37.5% | 64.1% | 43.8% |
| 4D | Local butterfly | 93.8% | 79.2% | 97.5% | 0.0% | 37.5% | 100.0% | 100.0% |
| 6D | Global FFT | 79.2% | 64.6% | 93.8% | 0.0% | 50.0% | 62.5% | 39.1% |
| 6D | Local butterfly | 87.5% | 64.6% | 100.0% | 0.0% | 37.5% | 100.0% | 100.0% |

### Finding A — Local coupling strongly improved this two-hop task

Across all four tensor layouts, local butterfly coupling achieved 96.9–100% hop-two accuracy. Global FFT coupling achieved 37.5–43.8%.

The feedback path matters: the second query uses the previously decoded candidate, not the correct intermediate from the dataset. That makes the test a real chained readout rather than two independent lookups.

This is a strong result for this particular synthetic relation task, not yet evidence of general reasoning. It needs replication on larger graphs, more seeds, harder distractors and independently generated relation rules.

### Finding B — No single operator won every retrieval metric

Global FFT coupling generally gave higher known top-1 accuracy or better contradiction abstention in some layouts. Local butterfly coupling generally gave higher known coverage and much stronger two-hop chain accuracy.

For the 2D local case, contradiction abstention was only 18.8%, so it is not safe to treat the current local readout as a reliable contradiction detector. A better conflict representation and calibrated reject policy are needed.

### Finding C — Unknown queries were rejected in this small test

The false-accept rate for the held-out unknown subjects was 0% in every reported case.

This result is limited by the small test population: 16 held-out unknown queries per topology/method when aggregating the two independent seeds. It does not establish robust open-set rejection against arbitrary distributions.

### Finding D — Missing information reduces coverage

For the 2D examples, known top-1 accuracy dropped from 91.7% to 70.8% at 25% feature dropout for global FFT, and from 85.4% to 70.8% for local butterfly. At 50% dropout, both were around 38–40%.

The abstention policy reduced coverage as the cue degraded. This is desirable when confidence is low, but the policy needs more testing for calibration quality and useful coverage.

## 5. Interpretation for MatrixFlow

PIL-003 suggests that the kind of coupling inside a field matters, not only its tensor rank or sample count.

The local butterfly method introduces a structured interaction along each axis. In this synthetic task, that operator preserved relational composition well enough for the decoded intermediate to support a second retrieval. The global FFT method has different strengths: it gives a global convolution/correlation mechanism and sometimes better conflict rejection.

The results do not establish that 6D is inherently better than 2D. All tested layouts had the same 1,024 samples; the different factorizations are an implementation choice. A genuine multidimensional advantage must come from the interaction topology, not the dimensional label by itself.

## 6. Limits

- Synthetic latent feature vectors and generated facts, not natural-language knowledge.
- Supplied candidate vocabulary; the decoder chooses among known candidate objects.
- Only two independent generated seeds, each repeated across architectures.
- Calibration and evaluation share the same broad synthetic data-generating distribution, despite using disjoint query examples.
- Contradiction abstention is inconsistent and needs improvement.
- No physical photonic system, optical component, laser or fabricated device was tested.
- CPU execution is a software numerical experiment, not evidence of a new physical substrate or consciousness.

## 7. Next experiment

PIL-004 should focus on conflict-aware local projection memory:
1. Store contradictory relations as an explicit competing state rather than merely adding a second object vector into the same trace.
2. Add a conflict detector based on multi-peak retrieval, score entropy and top-two margin.
3. Increase the number of independent seeds and unknown/contradictory holdout examples.
4. Introduce graph sizes of 128, 512 and 2,048 entities, plus longer three- and four-hop chains.
5. Compare global FFT, local butterfly and a conventional sparse associative baseline at equal memory budgets.
6. Measure cache footprint and CPU time separately from accuracy.

The strongest PIL-003 lead to take forward is the local butterfly coupling for chained relational retrieval. The next gate is to make its uncertainty and contradiction handling reliable before treating it as an intelligence substrate.

## Artifacts

- [PIL-003 aggregate results artifact](https://github.com/pirateal/MatrixFlow/actions/runs/53262385145)
- [PIL-003 experiment source](../experiments/projection_dynamics_pil003/)
- [PIL-003 workflow](../.github/workflows/matrixflow-projection-dynamics-pil003.yml)
