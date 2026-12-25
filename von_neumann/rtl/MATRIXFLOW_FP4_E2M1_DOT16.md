# MatrixFlow FP4 E2M1 16-Lane Dot-Product Unit

## Scope

matrixflow_fp4_dot16_e2m1 is the first numerical FP4 processing unit in
the MatrixFlow hardware branch. It is a 16-lane combinational dot-product
block. It accepts packed four-bit activations and weights, multiplies every
lane, accumulates the exact products in a wider signed integer, and rounds
once to a four-bit output.

This is separate from the symbolic four-bit lattice mesh. The mesh's bit-set
values are not floating point.

## Explicit FP4 format

The unit implements a finite E2M1 format:

| Bits | Field |
|---|---|
| 3 | Sign |
| 2:1 | 2-bit exponent |
| 0 | 1-bit fraction |

Exponent bias is 1. All 16 encodings are finite. There are no NaN or infinity
encodings in this project-level format. Both signed zero encodings decode to
numeric zero; output zero is canonicalized to 0000.

The decoded values are:

| Magnitude code | Exponent/fraction | Value |
|---|---|---:|
| 0 | 00/0 | 0 |
| 1 | 00/1 | 0.5 |
| 2 | 01/0 | 1 |
| 3 | 01/1 | 1.5 |
| 4 | 10/0 | 2 |
| 5 | 10/1 | 3 |
| 6 | 11/0 | 4 |
| 7 | 11/1 | 6 |

The sign bit negates nonzero values. The 16 four-bit encodings therefore
represent ±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4 and ±6.

Internally, each value is decoded to a signed integer q in half-unit steps:

    real_value = q / 2

The encoding is deliberately stated here rather than relying on an ambiguous
"FP4" label. This is a finite E2M1 datapath; it is not IEEE binary32 and it
does not implement IEEE special values.

## Dot-product datapath

For 16 activation/weight pairs:

    qA[i] = decode_e2m1(activation[i])
    qW[i] = decode_e2m1(weight[i])

    accum_q2 = Σ (qA[i] * qW[i])
    real_dot = accum_q2 / 4

Since each input is represented in half-unit steps, each exact product is in
quarter-unit steps. The unit sums all 16 integer products before performing
any FP4 rounding. This avoids rounding each product to FP4 before reduction.

The exact accumulator uses a signed 16-bit output for debug/verification.
For 16 lanes, the maximum absolute integer sum is 16 × 12 × 12 = 2304, so
this accumulator cannot overflow for the documented 16-lane configuration.

The output conversion compares the magnitude of accum_q2 with twice each
representable half-unit magnitude:

    candidates = [0, 1, 2, 3, 4, 6, 8, 12]
    distance(q) = abs(abs(accum_q2) - 2*q)

The nearest candidate is selected. Equal-distance ties select the candidate
with an even significand (round-to-nearest, ties-to-even). Output values
saturate to the maximum finite magnitude 6. There is no wraparound.

## Status outputs

- overflow: exact dot magnitude exceeds the maximum finite E2M1 value (6).
- inexact: the exact dot cannot be represented by the selected E2M1 result.
- underflow: the exact dot is nonzero but rounds to zero.

The accumulator is exposed as signed accum_q2 in quarter-unit scale. The
four-bit fp4_result is the rounded output.

## CPU-first verification

Run Python model tests:

    python -m unittest discover -s experiments/von_neumann -p "test_matrixflow_fp4_dot16_reference.py" -v

Run Icarus Verilog differential validation:

    python experiments/von_neumann/verify_matrixflow_fp4_dot16.py

The vector runner generates:
- every one of the 256 activation/weight encoding pairs in every lane
  position (4,096 single-lane cases);
- all-lanes-equal encoding combinations;
- directed positive/negative cancellation, minimum-value and saturation
  cases;
- deterministic random 16-lane vectors.

For every vector, the RTL accumulator, rounded FP4 result and all three flags
must exactly match the independent Python reference.

The GitHub Actions workflow also runs Yosys hierarchy, process, structural
checks and generic synthesis.

## Hardware limits and next work

This is a combinational dot-product prototype. It has no pipeline registers,
clock gating, array scheduler, activation memory, weight memory, bus interface
or multi-tile interconnect. Its result is one rounded FP4 scalar; a larger
neural operator will generally accumulate many products in a wider accumulator
and must define the boundary at which FP4 rounding occurs.

Generic Yosys synthesis is not a target-specific FPGA fit or placed-and-routed
ASIC analysis. No throughput, area, frequency, power or energy advantage is
claimed.

Next gates:
1. Validate the arithmetic exhaustively for small lane counts and compare
   against exact rational arithmetic.
2. Add parameterized lane counts and accumulator-width derivation.
3. Map multiple dot units into the rectangular MatrixFlow mesh with explicit
   data and event interfaces.
4. Compare this E2M1 path with FP16 and signed-INT4 paths on identical vectors.
5. Add registered/pipelined variants and characterize target-specific PPA.
