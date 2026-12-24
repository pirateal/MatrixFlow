# Pass 3b — Sparse Feedback Lattice

## Question

Can the local ring connectivity in Pass 3 be executed as an edge list rather than a dense N×N matrix, reducing recurrent work and memory traffic without changing the function?

## Method

The experiment builds one contractive dense recurrent matrix G, then converts its nonzero entries to CSR arrays (row pointers, column indices and weights). Dense and sparse paths use the same weights, input projection, tanh activation, readout, tolerance and stopping rule.

For E stored edges and batch B:

- Dense recurrent MACs per iteration: B*N*N.
- Sparse recurrent MACs per iteration: B*E.
- Dense G storage: 4*N*N bytes for float32.
- CSR storage: row pointers + 4*E bytes of int32 indices + 4*E bytes of float32 weights.

The reported byte estimates are simplified traffic models, not hardware-counter measurements. They include the matrix/edge representation, gathered state values, and state/drive buffers; cache reuse and actual memory transactions may differ.

## Verified smoke result

[GitHub Actions run 21](https://github.com/pirateal/MatrixFlow/actions/runs/51545626486) passed all tests and smoke benchmarks. For batch=2, N=8 and radius=1, the ring contained 24 edges. Dense and sparse paths both converged in 10 iterations and produced identical output. Recurrent MACs fell from 1,280 to 480 (2.67× fewer). Dense G occupied 256 bytes and CSR arrays 228 bytes.

However, measured median latency was 0.19022 ms dense versus 0.86296 ms sparse, about 4.54× slower for the sparse Python implementation. Its simplified estimated traffic was 548 bytes per iteration versus 384 bytes dense. This is expected for a tiny matrix and a row-loop Python reference: sparse arithmetic savings do not automatically translate into speed or lower traffic.

## Validation

Tests compare one dense update against one sparse update, compare converged fixed points, and check that sparse accounting is lower for a genuinely local ring. The smoke benchmark compares end-to-end CPU latency, including the shared input projection and readout.

## Run

```bash
python -m unittest discover -s experiments/computational_architecture -p "test_*.py" -v
python experiments/computational_architecture/sparse_feedback_lattice.py --smoke
```

## Hardware relevance

A CSR representation is a first step toward an FPGA neighborhood fabric or a CPU SIMD edge kernel. A more hardware-native layout would group each destination's neighbours into fixed-width local lanes, pad or bucket rows by degree, and update independent regions in parallel. Feedback dependencies still require successive state rounds; this is not asynchronous zero-delay computation.

The next experiment should implement a fixed-width neighbour-lane kernel (vectorized across batch and destination rows), compare against the row-loop CSR baseline and dense reference, and report actual memory counters where available.
