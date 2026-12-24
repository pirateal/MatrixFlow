# CPU CI Smoke Results

Run date: 2026-12-24  
Workflow: [MatrixFlow Computational Architecture, run 14](https://github.com/pirateal/MatrixFlow/actions/runs/51545351636)  
Runner: GitHub-hosted Linux CPU runner, Python 3.11, NumPy 2.4.6.

These are tiny smoke-test shapes intended to check execution and accounting. They are not performance benchmarks and must not be generalized to larger matrices or user hardware.

| Experiment | Shape | Max absolute error | Dense MACs | Factor MACs | Storage elements dense → factor | Median latency |
|---|---:|---:|---:|---:|---:|---:|
| Shared-latent fan-out | 4 heads, 16×24, rank 4, batch 3 | 3.81e-6 | 4,608 | 1,056 | 1,536 → 352 | dense 0.00644 ms; shared 0.00715 ms |
| 4D cross-lattice | O=4, I=5, OL=3, IL=4, rank 2, batch 2 | 2.15e-6 | 480 | 288 | 240 → 128 | dense 0.01837 ms; factor 0.03479 ms |
| Nonlinear feedback | batch 2, input 7, state 8, output 3 | 4.77e-7 vs stricter fixed-point reference | — | 1,440 total | 144 parameters | 0.14969 ms |

## Interpretation

- Shared-latent fan-out reduced the arithmetic count by 4.36× and stored weight elements by 4.36× in this generated shared-rank case, but its tiny NumPy execution was about 11% slower than dense.
- 4D cross-lattice reduced the arithmetic count by 1.67× and factor storage by 1.875×, but its tiny NumPy execution was about 1.90× slower than dense.
- The feedback lattice converged in 10 iterations with a final update residual of 5.30e-6. The recurrent matrix spectral norm was 0.72. The strict-reference output discrepancy was 4.77e-7.
- The feedback timing includes input projection, recurrent solve and readout. It is a single tiny CPU smoke measurement, not evidence of acceleration or low power.

The first two experiments demonstrate representation and operation-count opportunities, not a speedup. Their next step is a fair, larger-size benchmark with controlled BLAS threading and warm-up. The feedback lattice's next step is a sparse edge-list implementation compared against the dense recurrence at identical weights and stopping tolerance.
