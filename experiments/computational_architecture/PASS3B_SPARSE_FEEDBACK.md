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

## Validation

Tests compare one dense update against one sparse update, compare converged fixed points, and check that sparse accounting is lower for a genuinely local ring. The smoke benchmark compares end-to-end CPU latency, including the shared input projection and readout. The sparse implementation loops over destination rows in Python, so it is a transparent reference rather than an optimized kernel; it may be slower despite fewer MACs.

## Run

```bash
python -m unittest discover -s experiments/computational_architecture -p "test_*.py" -v
python experiments/computational_architecture/sparse_feedback_lattice.py --smoke
```

## Hardware relevance

A CSR representation is a first step toward an FPGA neighborhood fabric or a CPU SIMD edge kernel. A more hardware-native layout would group each destination's neighbours into fixed-width local lanes, pad or bucket rows by degree, and update independent regions in parallel. Feedback dependencies still require successive state rounds; this is not asynchronous zero-delay computation.
