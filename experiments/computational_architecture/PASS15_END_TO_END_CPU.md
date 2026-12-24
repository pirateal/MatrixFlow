# Pass 15 — End-to-End CPU Cost of Weighted 4D FP4

## Question

Pass 14 timed the recurrence after input conversion had already been performed. A practical CPU implementation must pay for converting byte-per-node input into four bit planes and reconstructing byte-per-node output. Pass 15 includes both costs.

## Timed paths

- Scalar: byte-per-node input → scalar weighted 4D recurrence → byte-per-node output.
- Bit-sliced: byte-per-node input → encode each 64-node tile into four uint64 planes → weighted bit-sliced recurrence → decode all output tiles back to bytes.

Both paths use the same deterministic input, coefficient field, topology, iteration count, and final output. The test compares every output node exactly before timing.

The recurrence and output allocation are timed. The input data generation and initial setup of the GF(16) multiplication table are outside the timed region. The bit-sliced path includes encoding and decoding in every timed repetition.

## CPU execution

GitHub Actions runs this native C++ experiment on its Ubuntu hosted CPU runner. The build uses `-O3 -march=native`, allowing the compiler to select instruction features available on that runner. CI prints the runner CPU model and flags alongside the benchmark.

## Workloads

- Smoke: 256 nodes, two iterations.
- Full: 1,327,104 nodes, eight iterations, seven measured repetitions after warmup.
- Exact full-output equality required.
- Bit-sliced state payload: 32 bytes per 64 nodes; byte reference: 64 bytes per 64 nodes.

## Interpretation

This is the end-to-end test needed before treating the bit-sliced kernel as a usable CPU execution path. Conversion can materially reduce the inner-kernel advantage. The result is specific to the hosted runner and this recurrence; it does not imply the same speedup for arbitrary workloads or for the user's PC. A subsequent pass should add an explicit SIMD byte baseline and report cache/memory behavior.
