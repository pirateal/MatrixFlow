# S60 Phase 2 Hosted Results — 2026-12-31

## Run and scope

- GitHub Actions run: https://github.com/pirateal/MatrixFlow/actions/runs/52912873125
- Branch: `matrixflow-babylonian-s60-v1`
- Tested commit: `12a5a4aca215f2329645432f1096fc4e82ef8982`
- Ubuntu x86-64: success
- Ubuntu ARM64: success
- Python test suite: 15/15 passed on each architecture.
- Both native C11 benchmarks compiled with `-O3 -std=c11 -Wall -Wextra -Werror`.
- Existing S60 arithmetic benchmark passed all five working-set correctness checks.
- Carry-table benchmark passed exact output comparison for all five working-set sizes.
- Artifacts:
  - x86-64: `18308346900`
  - ARM64: `18308079274`

## New correctness coverage

The added tests cover:
- all 7,200 (left digit, right digit, carry-in) lookup-table states;
- lookup addition versus quotient/remainder reference for randomized widths
  from 1 through 128 digits;
- packed-six round trips for all digit values 0..59;
- randomized packed-six round trips for digit counts 1..257;
- rejection of reserved six-bit codes 60..63;
- rejection of incorrect lengths and non-zero padding bits.

## Carry-table performance

Each item is an eight-digit S60 addition. Timings below are median nanoseconds
per item, from the nine-sample benchmark. Lookup speedup is
`divmod_time / lookup_time`; values below 1.0 mean the lookup table is slower.

| Working set per operand | x86 divmod ns/item | x86 lookup ns/item | x86 lookup speedup | ARM divmod ns/item | ARM lookup ns/item | ARM lookup speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 4 KiB | 3.150 | 4.129 | 0.763 | 5.932 | 8.109 | 0.732 |
| 32 KiB | 3.102 | 3.954 | 0.785 | 5.897 | 8.083 | 0.730 |
| 256 KiB | 3.098 | 3.995 | 0.775 | 5.906 | 8.192 | 0.721 |
| 2 MiB | 3.139 | 4.081 | 0.769 | 5.911 | 8.360 | 0.707 |
| 8 MiB | 3.145 | 4.070 | 0.773 | 5.927 | 8.430 | 0.703 |

## Interpretation

1. The lookup table is correct but slower than direct quotient/remainder carry
   arithmetic in this implementation on both tested architectures.
2. The x86 lookup implementation takes about 1.28–1.31 times as long as the
   arithmetic reference. ARM lookup takes about 1.37–1.42 times as long.
3. A small table fitting in cache does not guarantee a faster algorithm.
   The carry dependency and table load latency matter; compiler optimisation
   of constant division/remainder may also be effective.
4. The result argues against using a scalar dependent lookup for this kernel.
   It does not rule out vectorized table methods, bit-sliced logic, or lookup
   tables for more expensive operations such as reciprocal/multiplication.
5. The 15-test pass confirms the tested packed-six and lookup behavior, not
   performance superiority of either representation.

## Next steps

- Keep the carry lookup implementation as a measured comparison, not the
  default path.
- Benchmark packed-six storage against byte-per-digit storage with both
  compute-only and pack/unpack-inclusive timings.
- Prototype a six-plane bit-sliced S60 adder and compare with the scalar
  reference and MatrixFlow FP4 LUT fabric.
- Build an S60 workload adapter for existing MCCE flat/blocked/fused/lattice
  strategies; do not fork cache discovery or tile planning.
- Add reciprocal and multiplication workloads before deciding where S60
  tables are useful.
