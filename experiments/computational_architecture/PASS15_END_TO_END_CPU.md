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

## First hosted CPU result

The full workflow [run 107](https://github.com/pirateal/MatrixFlow/actions/runs/51551718889) completed successfully on GitHub Actions.

Runner details recorded by CI:
- CPU: Intel Xeon Platinum 8573C.
- Allocated CPUs: 4 logical CPUs (2 cores, 2 threads per core).
- Architecture: x86_64.
- Available features include AVX2, AVX-512, GFNI and VNNI.
- Compiler: Ubuntu GCC 15.2.0.
- Pass 15 compilation: `-O3 -march=native -std=c++17`.

Full workload:
- 1,327,104 nodes, eight iterations, weighted 4D torus.
- Exact output equality: true.
- Scalar byte path, full recurrence: 783.152276 ms.
- Bit-sliced path including input encoding, recurrence and output decoding: 16.701188 ms.
- Observed end-to-end ratio: 46.892×.
- State payload: 663,552 bytes versus 1,327,104 bytes.

The full-path ratio is lower than the Pass 14 inner-kernel ratio, as expected, because conversion is now included. It remains a scalar byte-per-node reference compared with a bit-sliced word-parallel kernel; the scalar compiler is allowed to use the runner's native instruction set, but there is not yet a hand-written AVX2/AVX-512 byte implementation. Therefore this is a stronger end-to-end CPU result, not a final comparison against an optimized SIMD design.

The smoke and full tests both required exact output agreement. A follow-up cleanup changed the benchmark checksum from XOR accumulation to addition and silenced the expected warning caused by including the prior benchmark translation unit; CI will rerun on the follow-up commit.
