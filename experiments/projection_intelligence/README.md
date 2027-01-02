# Projection Intelligence experiment (PIL-001)

This directory contains a CPU-only phase-coded information-field experiment.

- `projection_field_lab.py`: phase-coded tensor projections, circular-convolution binding, correlation unbinding, superposition, phase-only noisy-query projection, dense-matrix baseline, and two-hop relational feedback.
- `test_projection_field_lab.py`: deterministic numerical correctness checks.
- `aggregate_reports.py`: cross-runner report validation and summary generation.

The benchmark holds each 2D/3D/4D/6D tensor at 256 complex samples so topology is compared at equal storage volume. It tests 8/16/32/64 bound key/value pairs.

This is a digital numerical model inspired by coherent wave operations. It is not a physical photonic processor or proof of general intelligence. See [PIL-001 design and interpretation](../../docs/PROJECTION_INTELLIGENCE_PIL001.md).

Hypercluster workflow: [MatrixFlow Projection Intelligence Hypercluster](../../.github/workflows/matrixflow-projection-intelligence.yml).
