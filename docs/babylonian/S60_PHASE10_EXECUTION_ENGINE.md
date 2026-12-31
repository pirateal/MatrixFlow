# S60 Phase 10 — Reusable execution engine

## Implementation

The architecture-aware S60 planner is now connected to callable C kernels through:

- `experiments/babylonian_s60/s60_engine.h`
- `experiments/babylonian_s60/s60_engine.c`
- `experiments/babylonian_s60/s60_dispatch.h`

The engine owns reusable scratch buffers. The public automatic entry point selects a kernel from the supplied architecture, cache topology, active digit-array size, and chain length. A second explicit-kernel entry point exists for qualification and controlled benchmarking; it is not the production policy path.

Available kernels:

1. Flat binary digit arithmetic.
2. Cache-tiled binary digit arithmetic.
3. Six-plane, 64-lane S60 arithmetic with input/output conversion included.

The arithmetic contract remains identical for all kernels: first stage computes `a+b+carry_in`; later stages compute `previous_sum+c+previous_carry`. Each stage emits a base-60 digit and a one-bit carry.

## Correctness qualification

`test_engine.c` checks automatic selection, forced execution, exact outputs, irregular-length fallback, and exhaustive single-digit six-plane addition for all 3,600 digit pairs with both carry-in values.

The hosted x86-64 and ARM64 workflow compiles and executes this test with warnings treated as errors.

## Performance qualification

`bench_engine.c` measures forced flat, cache-tiled, and six-plane kernels, then measures the automatic selector on the same input data. Each measurement includes the engine's input conversion, arithmetic, and output conversion costs. It uses three repetitions and reports the median.

The benchmark sweeps 256 KiB and 1 MiB per digit array at 8 and 128 stages. It reads available Linux cache topology from sysfs and supplies those values to automatic dispatch. If topology cannot be read, the automatic selector receives zero cache sizes and conservatively selects the flat fallback.

CI validates all 12 forced-kernel and four automatic-dispatch timing records on both x86-64 and ARM64. Timing values are diagnostic, not hard pass/fail thresholds: correctness is mandatory, while performance policy will be tuned from repeated runner evidence.

## Current status and limitations

- The reusable execution API and three kernels are implemented on `matrixflow-babylonian-s60-v1`.
- The execution and benchmark tests have been added to the hosted workflow.
- Final hosted validation is pending; do not treat the new engine as qualified until the latest workflow completes successfully on both architectures.
- The explicit kernel interface is intended for testing and benchmarking. The automatic selector remains conservative.
- This is a research execution engine, not yet integrated into the general MatrixFlow runtime or distributed worker scheduler.
