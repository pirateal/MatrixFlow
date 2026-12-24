# CPU CI Smoke Results

Run date: 2026-12-24

- Base workflow: [MatrixFlow Computational Architecture, run 14](https://github.com/pirateal/MatrixFlow/actions/runs/51545351636)
- Sparse-feedback workflow: [MatrixFlow Computational Architecture, run 21](https://github.com/pirateal/MatrixFlow/actions/runs/51545626486)
- Algebra-validation workflow: [MatrixFlow Computational Architecture, run 27](https://github.com/pirateal/MatrixFlow/actions/runs/51545840038)
- Runner: GitHub-hosted Linux CPU runner, Python 3.11, NumPy 2.4.6.

These are tiny smoke-test shapes intended to check execution and accounting. They are not performance benchmarks and must not be generalized to larger matrices or user hardware.

| Experiment | Shape | Max absolute error | Dense MACs | Factor MACs | Storage elements dense → factor | Median latency |
|---|---:|---:|---:|---:|---:|---:|
| Shared-latent fan-out | 4 heads, 16×24, rank 4, batch 3 | 3.81e-6 | 4,608 | 1,056 | 1,536 → 352 | dense 0.00644 ms; shared 0.00715 ms |
| 4D cross-lattice | O=4, I=5, OL=3, IL=4, rank 2, batch 2 | 2.15e-6 | 480 | 288 | 240 → 128 | dense 0.01837 ms; factor 0.03479 ms |
| Nonlinear feedback | batch 2, input 7, state 8, output 3 | 4.77e-7 vs stricter fixed-point reference | — | 1,440 total | 144 parameters | 0.14969 ms |
| Sparse feedback | batch 2, state 8, ring radius 1, 24 edges | 0.0 dense/sparse output difference | 1,280 | 480 | dense G 256 B → CSR 228 B | dense 0.19022 ms; sparse 0.86296 ms |

## Pass 4 — Exhaustive 4-bit algebra validation

The CI run exhaustively checked five 16×16 operator tables (256 entries each) and all 16^3 GF(16) multiplication associativity triples. It confirmed:

- GF(16) has 15 nonzero elements and all 15 have multiplicative inverses.
- Z16 has 8 multiplicative units.
- XOR is self-inverse.
- The operator outputs differ for 255 of the 256 input pairs across the five compared operators.

This verifies the selected algebra definitions; it does not benchmark an FPGA implementation or define IEEE FP4.

## Interpretation

- Shared-latent fan-out reduced the arithmetic count by 4.36× and stored weight elements by 4.36× in this generated shared-rank case, but its tiny NumPy execution was about 11% slower than dense.
- 4D cross-lattice reduced the arithmetic count by 1.67× and factor storage by 1.875×, but its tiny NumPy execution was about 1.90× slower than dense.
- The feedback lattice converged in 10 iterations with a final update residual of 5.30e-6. The recurrent matrix spectral norm was 0.72. The strict-reference output discrepancy was 4.77e-7.
- The sparse feedback path used 2.67× fewer recurrent MACs and matched the dense output exactly in the smoke case. It was about 4.54× slower because this Python reference loops over rows and gathers sparse neighbours. Its simplified estimated traffic was 548 bytes per iteration versus 384 bytes for dense, illustrating how sparse metadata and gathers can erase theoretical savings at tiny sizes.
- The feedback timings include input projection, recurrent solve and readout. They are single tiny CPU smoke measurements, not evidence of acceleration or low power.

The first experiments demonstrate representation and operation-count opportunities, not a speedup. The next step is a larger, fair benchmark with controlled BLAS threading, warm-up, multiple matrix sizes and optimized sparse kernels. The sparse path is especially promising as an architecture mapping target, but the current Python implementation is not fast.
