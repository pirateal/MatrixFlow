# Pass 16 — Explicit AVX2 Byte Baseline for Weighted 4D FP4

## Purpose

Pass 15 measured the complete byte-to-bit-slice-to-byte path. Pass 16 adds an explicit AVX2 byte-per-node implementation of the exact same weighted 4D recurrence. This is a more demanding CPU baseline than the scalar oracle.

## Implementation

- State remains one byte per logical node (values 0–15).
- Each tile stages its eight directional neighbour fields.
- AVX2 processes 32 byte-valued nodes per vector.
- GF(16) multiplication by each tile/direction coefficient is implemented using byte-lane shifts, masks and XOR.
- The nonlinear S-box uses AVX2 byte shuffle lookup.
- Both scalar and AVX2 paths execute the same eight-direction weighted toroidal recurrence and iteration count.

The AVX2 test compares every output byte before timing. It requires AVX2 support and compiles with `-O3 -march=native` on the hosted CPU.

## Workloads

- Smoke: 1,024 nodes, two iterations.
- Full: 1,327,104 nodes, eight iterations, seven repeats.
- Input generation and GF(16) scalar lookup setup occur outside timing.
- Both paths include recurrence allocation, neighbour addressing/staging and final byte output.

## Why this matters

Pass 14 and Pass 15 compare bit-sliced execution with a scalar byte reference. Pass 16 measures a vectorized byte representation directly. It helps determine whether bit-slicing still wins when the conventional byte representation also uses the CPU's vector hardware.

The AVX2 path is an explicit SIMD baseline, not a hand-tuned AVX-512 implementation. Results are specific to the GitHub-hosted CPU model recorded in CI.

## First full hosted CPU result

[GitHub Actions run 115](https://github.com/pirateal/MatrixFlow/actions/runs/51552183058) passed on the Xeon Platinum 8573C runner. Full workload: 1,327,104 nodes, eight iterations, exact output match.

- Scalar byte path: 669.505051 ms.
- Explicit AVX2 byte path: 129.050313 ms.
- AVX2 versus scalar: 5.188×.
- AVX2 state remains 1,327,104 bytes.

This is the conventional vectorized byte baseline we needed. The Pass 15 bit-sliced end-to-end path was 16.70 ms on the earlier run and 16.16 ms on this workflow run. The latter number is from a different workflow execution, so treat cross-run ratios as indicative rather than a controlled head-to-head comparison. A dedicated same-process three-way benchmark is the next step.
