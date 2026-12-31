# S60 Initial Hosted Results — 2026-12-31

## Run

- GitHub Actions: https://github.com/pirateal/MatrixFlow/actions/runs/52912135678
- Branch: `matrixflow-babylonian-s60-v1`
- Workflow commit: `6997bd4fc9a5afcb241a20798caf77cd9930c861`
- Result: x86-64 and ARM64 jobs both succeeded.
- Python tests: 8/8 passed on each architecture.
- Native C11 benchmark: compiled with `-O3 -std=c11 -Wall -Wextra -Werror`;
  all five working-set profiles passed exact decoded-output comparison.
- Artifacts: x86-64 ID `18308675154`; ARM64 ID `18307937202`.

## Measurements

All times below are aggregate nanoseconds over five repetitions. Each item is
a four-digit base-60 integer represented by four bytes. The S60 implementation
performs digit-wise carry arithmetic; the baseline adds the same logical values
as packed uint32 integers modulo 60^4. Every output was decoded and compared
exactly. Different checksum values are expected because the byte encodings
differ; checksums are not used as the correctness criterion.

| Working set | x86-64 S60 | x86-64 uint32 | x86-64 ratio | ARM64 S60 | ARM64 uint32 | ARM64 ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 4 KiB | 10,017 ns | 994 ns | 10.08x | 11,159 ns | 1,636 ns | 6.82x |
| 32 KiB | 87,924 ns | 17,053 ns | 5.16x | 99,890 ns | 20,196 ns | 4.95x |
| 256 KiB | 718,396 ns | 166,533 ns | 4.31x | 756,230 ns | 144,501 ns | 5.23x |
| 2 MiB | 5,861,816 ns | 1,396,896 ns | 4.20x | 6,056,008 ns | 1,441,246 ns | 4.20x |
| 16 MiB | 48,926,322 ns | 19,143,101 ns | 2.56x | 48,443,334 ns | 12,327,447 ns | 3.93x |

Ratio is S60 time divided by uint32 time; lower is better for the baseline.

## Interpretation

1. Correctness is established for the tested integer/fixed-point primitives and
   the native four-digit addition workload on both architectures.
2. In this first microbenchmark, digit-wise base-60 carry arithmetic is slower
   than native uint32 addition on both runners. This is expected: the CPU has
   direct hardware support for binary integer addition, while the S60 path
   performs per-digit division/remainder and carry handling.
3. The small 4 KiB timings are extremely short and should not be overinterpreted.
   Repeat with longer timed batches and multiple independent runs before making
   claims about cache-size effects.
4. This test does not establish that MatrixFlow's cache-resident fabric is
   faster. It is a representation/arithmetic baseline, not yet an integration
   with the existing FP4 cache kernels.
5. Cache inventory JSON was uploaded as part of each runner artifact. The next
   workflow revision should also print a compact cache summary into the job log
   to make comparisons easier without downloading artifacts.

## Next experiments

- Add repeated benchmark rounds and report medians/minima.
- Add FP4-pair storage and packed-six-bit S60 storage as separate layouts.
- Add array-of-structures versus structure-of-arrays and cache-blocked layouts.
- Integrate the S60 tile kernel with MatrixFlow's existing cache-compute engine
  and FP4 kernels only after preserving a scalar exact reference.
- Add multiplication/reciprocal-table workloads and exact matrix workloads.
