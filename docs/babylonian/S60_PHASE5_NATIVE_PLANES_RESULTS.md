# S60 Phase 5 — Native bit-plane storage results

Date: 2026-12-31  
Branch: `matrixflow-babylonian-s60-v1`  
Hosted validation: [workflow run 52916054424](https://github.com/pirateal/MatrixFlow/actions/runs/52916054424)  
Tested commit: `0bd275da0322667b32ddc023231e917503981d3a`

## Objective

Phase 4 showed that the six-plane Boolean adder was correct but slow when every 64-digit batch was transposed from byte arrays into bit planes and back. Phase 5 removes those repeated transposes from the timed kernel.

The native representation stores the operands, sum, and carry signals directly as bit planes:

- six planes for operand A;
- six planes for operand B;
- one plane for carry-in;
- six planes for sum;
- one plane for carry-out.

That is 20 bits per S60 digit (2.5 bytes), compared with five byte arrays (40 bits / 5 bytes per digit) in the byte-oriented reference. Native-plane working storage is therefore 50% smaller for this input/output set.

Each 64-bit word processes 64 independent S60 digits in parallel. The six-stage Boolean adder and modulo-60 correction are unchanged. Only the data layout and conversion boundary changed.

## Correctness and benchmark method

The new native path is initialized directly into planes. Its output is verified lane-by-lane against independently regenerated scalar inputs and the exact reference rule:

`sum = (a + b + carry_in) mod 60`  
`carry_out = lfloor(a + b + carry_in)/60floor`

It also computes logical-order hashes and requires exact agreement with the byte-array scalar reference. This check passed for all five working sets on both architectures.

The native path is timed in its native representation, with no byte-to-plane or plane-to-byte conversion inside the timed loop. This is a compute-kernel comparison, not an end-to-end conversion benchmark. It is appropriate when MatrixFlow keeps data in the native plane layout across multiple operations. Conversion cost still matters at ingress/egress and must be measured separately before deciding how to deploy it.

The native path uses the same MCCE-derived L1/L2/L3 tile sizes as the scalar and transposed-plane paths. Five timing samples are taken per working set and the median is reported.

## Hosted results

Median nanoseconds per S60 digit:

| Architecture | Working set | Byte scalar | MCCE tiled scalar | Transposed bit-plane | Native bit-plane |
|---|---:|---:|---:|---:|---:|
| ARM64 | 256 KiB | 1.1357 | 0.5776 | 3.8524 | **0.1800** |
| ARM64 | 1 MiB | 1.3171 | 0.5870 | 3.8844 | **0.1850** |
| ARM64 | 4 MiB | 1.1078 | 0.5906 | 3.9028 | **0.1832** |
| ARM64 | 16 MiB | 1.1283 | 0.5861 | 3.8580 | **0.1917** |
| ARM64 | 64 MiB | 1.1594 | 0.5829 | 3.8588 | **0.1897** |
| x86-64 | 256 KiB | 0.3630 | 0.3692 | 9.0342 | **0.3489** |
| x86-64 | 1 MiB | 0.3640 | 0.3755 | 9.0316 | 0.3670 |
| x86-64 | 4 MiB | 0.3674 | 0.3715 | 9.0211 | 0.3698 |
| x86-64 | 16 MiB | 0.3860 | 0.4068 | 9.0299 | **0.3679** |
| x86-64 | 64 MiB | 0.4142 | 0.4151 | 9.8052 | **0.3752** |

### Interpretation

- **ARM64:** Native bit-plane storage measured 6.05–7.12 times faster than byte scalar across these five working sets. It also measured 3.11–3.28 times faster than MCCE tiled scalar. This is a strong result on this particular hosted ARM64 allocation.
- **x86-64:** Native bit-plane storage was approximately tied with byte scalar at 1–4 MiB and up to about 10% faster at 64 MiB. It did not reproduce the ARM64 advantage.
- **Transposed bit-plane:** remains much slower because conversion overhead dominates. The difference between transposed and native bit-plane timing is direct evidence that persistent native layout is essential to this approach.
- **Storage:** the native layout uses half the working storage of the five byte-array reference representation for the same input and output signals.
- **Cache tiling:** the earlier ARM64 scalar-tile improvement is still visible, but native bit planes are faster in this run. x86-64 scalar tiling remains close to flat scalar.

These are encouraging measurements, not yet a general claim that S60 is faster on all CPUs. The x86 and ARM runner types differ, and this run represents one fresh allocation per architecture. We need repeat runs and an end-to-end pipeline benchmark.

## Next validation gates

1. Repeat this exact commit on fresh x86-64 and ARM64 runner allocations to test stability.
2. Add an end-to-end pipeline benchmark that includes initial conversion, at least two chained S60 operations, and final conversion. This will establish the break-even reuse count.
3. Test a fused two- or three-stage S60 kernel, keeping the six-plane values resident between stages.
4. Compare native plane tile sizes with the detected cache topology, rather than assuming the current planner's tile is optimal for this representation.
5. Only after these gates, consider making native planes a preferred MatrixFlow S60 representation.

## Reproduction

The existing workflow compiles and runs the benchmark on Ubuntu x86-64 and ARM64:

`.github/workflows/matrixflow-babylonian-s60.yml`

Raw JSONL results and runner/cache metadata are uploaded as workflow artifacts. No changes were made to `main`.
