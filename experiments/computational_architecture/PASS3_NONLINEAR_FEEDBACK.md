# Pass 3 — Nonlinear Feedback Lattice

## Purpose

Test whether a spatially structured recurrent state can perform useful iterative computation while reusing a shared input projection. This is a new computational primitive, not a compression method and not evidence of clockless or zero-energy computation.

## State equation

For batch input X in R^(B×D), recurrent state S_t in R^(B×N), input map U in R^(N×D), and recurrent map G in R^(N×N):

```
P = X U^T                         # computed once
S[t+1] = tanh(S[t] G^T + P)       # recurrent update
Y = S[fixed_point] V^T            # readout
```

The input drive P is reused at every iteration. The recurrent state can be partitioned into lattice regions; the prototype creates a ring-local coupling matrix with a configurable neighbourhood radius.

## Stability condition

The scalar tanh function is 1-Lipschitz. If the induced Euclidean operator norm satisfies `||G||_2 < 1`, then the state-update map is a contraction:

```
||F(S1)-F(S2)||_F <= ||G||_2 ||S1-S2||_F
```

The Banach fixed-point theorem therefore guarantees one fixed point and convergence from any initial state in exact arithmetic. The code scales the generated ring matrix to a requested norm below one and refuses matrices that violate the condition. This is a sufficient condition, not a necessary one; matrices with norm >= 1 may still converge for particular inputs, but this solver does not claim it.

## Accounting

For batch B, input dimension D, state dimension N, output dimension O, and K iterations:

- Shared input projection: B*N*D MACs, once.
- Recurrent updates: K*B*N*N MACs.
- Readout: B*O*N MACs.
- Parameters: N*N + N*D + O*N elements.
- Live state: B*N elements (excluding temporary buffers and framework overhead).

The reported total is a dense-G accounting upper bound. The ring matrix is sparse, so a sparse/edge-list implementation could reduce recurrent arithmetic to the number of actual edges. This first version intentionally uses dense NumPy multiplication as a transparent reference; it does not yet exploit sparse locality.

## CI smoke result

The GitHub CPU smoke run used batch=2, input_dim=7, state_dim=8, output_dim=3, local_radius=1 and coupling=0.72. It converged in 10 iterations, with final update residual 5.30e-6 and maximum output discrepancy 4.77e-7 against a stricter fixed-point reference. The reported dense-G accounting was 1,440 MACs and the measured median latency was 0.14969 ms on that hosted runner. This is a tiny correctness smoke test, not an acceleration or energy result. Full cross-experiment measurements are in `CPU_CI_SMOKE_RESULTS.md`.

## What this experiment can and cannot establish

It can establish numerical convergence under the stated contraction condition, count operations, and compare a computed fixed point against a stricter reference solve. It cannot establish energy efficiency, physical clocklessness, or acceleration. Each recurrence step is real work. A hardware implementation may execute independent region updates in parallel, but feedback dependencies still impose propagation and iteration latency.

## Run

```bash
python -m unittest discover -s experiments/computational_architecture -p "test_*.py" -v
python experiments/computational_architecture/nonlinear_feedback_lattice.py --smoke
```

## Next falsifiable experiment

Implement the same ring graph using an edge-list / block-sparse update and compare it with the dense reference at identical weights, batch, tolerance and stopping criterion. Report edge MACs, bytes moved, convergence iterations and same-process latency. Only then assess whether locality yields a useful CPU/FPGA mapping.
