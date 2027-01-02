# PIL-003 — Structured Projection Dynamics

PIL-003 investigates whether information projection becomes more useful when the field has explicit local coupling, semantic feature overlap, controlled feedback and an abstaining readout.

## Compared coupling operators

Every field contains 1,024 complex64 samples and is tested as 2D, 3D, 4D and 6D arrays with equal sample count.

### Global FFT coupling

- Encode a complex feature field onto a unit-magnitude Fourier phase spectrum.
- Bind subject and relation by multidimensional circular convolution.
- Store subject/relation/object records by superposition.
- Retrieve by conjugate-spectrum correlation.

### Local butterfly coupling

- Encode a feature field as a normalized pointwise phase field.
- Compose subject and relation with local phase-key multiplication.
- Transform the value through a product of adjacent 2×2 unitary butterfly couplings, one pass per tensor axis.
- Store the local-coupled field by superposition.
- Retrieve by phase-key unbinding followed by the inverse local butterfly transforms.

The local butterfly uses adjacent pairs on each axis. It is a digital unitary transformation, not a physical optical propagation simulation. It creates explicit axis-structured coupling and provides a testable distinction from global circular convolution.

## Structured information

Entities are generated as sums of overlapping latent complex feature vectors. Objects are a separate codebook.

The memory contains:
- 48 unique subject/relation/object facts;
- 16 additional subjects with a second, conflicting object fact;
- 32 object candidates.

The evaluation contains:
- unique known facts split into disjoint calibration and holdout subsets;
- unknown subjects generated from a separate feature population;
- contradictory subjects split into calibration and holdout subsets.

The decoder ranks the supplied object candidates using normalized complex correlation. An acceptance threshold is calibrated on separate known, unknown and contradictory examples using the top score and top-two margin. Evaluation reports abstention instead of forcing every query to return an answer.

This is open-set rejection against a supplied candidate vocabulary, not open-vocabulary generation.

## Missing and noisy cues

Known holdout subjects are tested with feature dropout of 0%, 25% and 50%, and additive complex noise at relative sigma 0, 0.25 and 0.50. For each condition the report includes top-1 accuracy, coverage and selective accuracy.

## Feedback test

A separate 32-chain, two-relation task decodes the first intermediate entity and feeds that decoded entity into the second query. It reports hop-one and hop-two exact candidate hits.

## Hypercluster

Four independent CPU workers run the same two deterministic seeds across x86-64 and ARM64. The aggregator verifies discrete cross-architecture outcomes and reports mean metrics across the four worker datasets.

## Run locally

~~~bash
python -m pip install numpy==2.2.6
python experiments/projection_dynamics_pil003/test_projection_dynamics_lab.py
python experiments/projection_dynamics_pil003/projection_dynamics_lab.py --shard-index 0 --arch x86_64 --output-dir pil003-results
python experiments/projection_dynamics_pil003/aggregate_pil003_reports.py --input-dir pil003-results --output-dir pil003-summary
~~~

## Limits

- The entity/feature distributions are synthetic.
- The decoder still uses a supplied candidate vocabulary.
- The readout threshold is calibrated on a subset of the same generated distribution; a deployed system needs independent calibration.
- This is not a language benchmark, general reasoning demonstration, physical photonic computer, or evidence of consciousness.
