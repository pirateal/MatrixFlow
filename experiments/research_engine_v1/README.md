# MatrixFlow Experimental Research Engine v1

A CPU-first, reproducible experiment harness. It extends the successful single-runner lab without changing that baseline.

## First release components
- HardwareProbe: guest-visible CPU flags, cache topology, memory and disk inventory.
- StructureGenerator: seeded N-dimensional Z16 lattice generation.
- ComputeEngine: deterministic nonlinear mapping, FP4 nibble packing, and tiled Z16 matrix multiplication.
- Validator: unit tests and reference-result comparisons.
- ResearchDatabase: timestamped JSON reports plus append-only JSONL history.

## Run locally
python -m pip install numpy pytest
pytest -q experiments/research_engine_v1/tests
python experiments/research_engine_v1/engine.py

## Interpretation rules
- FP4 test is exact packing of 4-bit symbols, not lossless conversion of arbitrary floating-point values.
- The nonlinear map is a candidate transformation, not claimed to be invertible.
- Z16 arithmetic is checked against an independent direct matrix-product reference.
- Runner CPU flags/cache values are guest-visible observations, not proof of physical host capability.
- Timings are measurements of the current runner and must not be generalized without repeated runs.

## Next experiments
1. Sweep lattice dimensions and tile sizes.
2. Add memory-traffic accounting and conventional baselines.
3. Search candidate nonlinear maps and measure collisions, entropy and reversibility.
4. Add repeated-run statistics and machine-readable comparison reports.
5. Extend the same protocol to multi-runner communication and neural-weight workloads.
