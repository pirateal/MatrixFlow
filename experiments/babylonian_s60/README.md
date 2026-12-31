# MatrixFlow Babylonian S60 Computing

This experiment studies Old Babylonian sexagesimal (base-60) arithmetic as an
alternative mathematical representation for computational structures.

It does not claim that the Babylonians had electronic computers, binary logic,
or modern floating-point notation. It separates historically informed notation
from explicit modern implementation choices.

## First implementation

- `s60.py`: exact integer and fixed-point S60 arithmetic, reciprocal
  termination, FP4-nibble digit mapping, and exact matrix multiplication.
- `test_s60.py`: exhaustive one-digit arithmetic tests, deterministic
  multi-digit tests, reciprocal tests, and matrix tests.
- `bench_s60.c`: native C11 cache-working-set comparison of four-digit S60
  carry arithmetic against packed `uint32_t` arithmetic.

An S60 digit is in [0,59]. The FP4 mapping stores it as two nibbles:
high = digit >> 4, low = digit & 15. Only 60 of 256 nibble pairs are valid.
This is an encoding experiment, not a historical Babylonian representation.

## Run locally

```sh
python -m unittest discover -s experiments/babylonian_s60 -v
cc -O3 -std=c11 -Wall -Wextra -Werror experiments/babylonian_s60/bench_s60.c -o /tmp/bench_s60
/tmp/bench_s60
```

The native benchmark reports timings and exact-output validation. Its first
version is a narrow arithmetic microbenchmark, not evidence that S60 is faster
overall. Working sets are 4 KiB, 32 KiB, 256 KiB, 2 MiB and 16 MiB. Record
runner cache topology alongside every result.

## Next gates

1. Validate x86-64 and ARM64 arithmetic correctness.
2. Add cache-blocked and structure-of-arrays layouts.
3. Compare S60 scalar, packed FP4-pair, and conventional integer encodings.
4. Add S60 matrix and multidimensional workloads.
5. Only then evaluate distributed execution across MatrixFlow workers.
