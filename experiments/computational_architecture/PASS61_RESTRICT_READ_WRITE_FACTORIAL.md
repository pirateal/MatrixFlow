# Pass61 — Read-Side / Write-Side Restrict Factorial

## Objective

Pass61 separates Pass60's alias contract into three candidates:

1. Read-side restrict: src and input are restrict-qualified; buffer0 and buffer1 are not.
2. Write-side restrict: buffer0 and buffer1 are restrict-qualified; src and input are not.
3. All-pointer restrict: all four pointers are restrict-qualified.

The baseline is the same pointer kernel with no restrict qualifiers. Every array is separately allocated, so all three contracts are valid for the actual benchmark calls. The arithmetic, row-major traversal and data movement remain identical.

## Exactness and CI

- All four outputs are compared byte-for-byte against the preferred serial Pass47/ANF result before timing is accepted.
- Side-2 also compares the decoded result against the independent scalar byte oracle.
- Sides 2, 3 and 4 test the read-side, write-side and combined contracts.
- Both GCC/Linux and MSVC/Windows compilation, exactness and full six-size benchmarks passed in [Pass61 workflow run #1](https://github.com/pirateal/MatrixFlow/actions/runs/51709749163).
- All 36 timing records reported exact_match=true and retained the 120-byte coefficient table.

## Method

Each case runs four recurrence iterations with seven timed repeats. Median timings are reported, with measurement order rotated across direct, read-restrict, write-restrict and all-restrict variants.

The benchmark covers lattice sides 8, 12, 16, 20, 22 and 24. Gain is direct-baseline time divided by candidate time; values above 1 are faster.

The hosted runners expose four logical processors. This is a single-threaded dataflow benchmark; worker scheduling is not part of the comparison.

## Linux/GCC

| Tiles/axis | Read-side restrict | Write-side restrict | All-pointer restrict |
|---:|---:|---:|---:|
| 8 | 0.9708× | 0.9788× | 0.9681× |
| 12 | 1.0028× | 1.0037× | 1.0032× |
| 16 | 0.9992× | 0.9988× | 1.0029× |
| 20 | 0.9954× | 0.9970× | 0.9976× |
| 22 | 1.0010× | 1.0009× | 1.0013× |
| 24 | 0.9966× | 0.9955× | 0.9990× |
| **Geometric mean** | **0.9942×** | **0.9957×** | **0.9953×** |

All three candidates are slightly slower overall:
- Read-side restrict: about 0.58% slower.
- Write-side restrict: about 0.43% slower.
- All-pointer restrict: about 0.47% slower.

The side-8 regression dominates much of the aggregate; larger cases mostly move within a few tenths of one percent of baseline. This shows that Pass60's GCC gain from its all-pointer candidate was not robust across a differently isolated/repeated compiler build.

## Windows/MSVC

| Tiles/axis | Read-side restrict | Write-side restrict | All-pointer restrict |
|---:|---:|---:|---:|
| 8 | 1.0348× | 1.0326× | 1.0353× |
| 12 | 0.9962× | 1.0069× | 0.9881× |
| 16 | 1.0133× | 1.0026× | 1.0086× |
| 20 | 1.0011× | 0.9951× | 0.9983× |
| 22 | 0.9968× | 0.9949× | 0.9998× |
| 24 | 0.9787× | 0.9884× | 0.9980× |
| **Geometric mean** | **1.0033×** | **1.0033×** | **1.0046×** |

The candidates are nearly neutral:
- Read-side restrict: about 0.33% faster.
- Write-side restrict: about 0.33% faster.
- All-pointer restrict: about 0.46% faster.

The small size-8 win is offset by regressions around side 24. These gains are below a robust promotion threshold and may be within ordinary hosted-runner timing variation.

## Interpretation and decision

1. Pass60's strong GCC/MSVC split does not persist as a clean result when read and write groups are separated.
2. Restrict qualifiers alone produce effects mostly below 1% in this factorial run.
3. Neither read-side nor write-side restrictions consistently dominate the other.
4. The data is not sufficient to justify a source-level alias annotation in the production kernel.

**Decision: do not promote Pass61.** Keep it as a completed alias-analysis experiment and leave the production serial kernel and optional Pass51 parallel path unchanged.

The next useful optimisation should be grounded in the generated code or a target-hardware profile, rather than continuing to layer qualifiers based on sub-1% hosted-runner changes.

## Reproduction

Run run_fp4_weighted_4d_restrict_factorial_windows.bat from this directory. It builds with MSVC when available, otherwise MinGW GCC, runs scalar-oracle and differential exactness tests, then benchmarks the four variants across six lattice sizes.
