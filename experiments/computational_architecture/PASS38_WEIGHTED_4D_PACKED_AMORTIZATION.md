# Pass 38 — Persistent Packed Execution on the Weighted 4D Lattice

## Objective

Pass37 measured packed-state amortization on a simple independent four-bit Boolean transform. Pass38 moves that question into MatrixFlow's actual heterogeneous weighted 4D toroidal recurrence: eight directional neighbours, coordinate-dependent GF(16) coefficients, and the nonlinear inverse-affine S-box.

## Three matched execution paths

1. AVX2 byte-per-node: Pass16's vectorized weighted 4D recurrence.
2. Resident bit-sliced: Pass14's 64-node four-plane tile recurrence; state and input are converted before timing and remain in the packed representation.
3. Packed end-to-end: AVX2 packs byte tiles into four 64-bit planes, runs the weighted 4D recurrence, and SWAR decodes the final state. Both state and input conversion are included.

All three execute identical topology, directional coefficients, input tensors, and iteration count. Every output is checked byte-for-byte against the Pass14 scalar reference before timing is accepted.

## Memory accounting

For each 64-node tile:
- Byte state: 64 bytes; byte input: 64 bytes.
- Bit-sliced state: 32 bytes; bit-sliced input: 32 bytes.

The two-array payload therefore falls from 128 to 64 bytes per tile. This is a representation change, not lossless compression and not a claim about total process working set. Output buffers, next-state allocations, and neighbour staging also consume memory.

## Timing policy

- One process and identical seeded inputs.
- Warm all three paths, rotate sample order, and report median.
- AVX2 timing includes the weighted recurrence and its byte state allocations.
- Resident bit-sliced timing includes the weighted recurrence and packed output allocation; initial packing is outside the timer.
- Packed end-to-end timing includes AVX2 packing of both state and input, the complete bit-sliced recurrence, and SWAR output decoding.
- Input generation, scalar oracle, and correctness comparisons are outside the timed intervals.

## Cache sweep on the target Windows machine

Use \`run_fp4_weighted_4d_packed_amortization_windows.bat\`. It measures side lengths 8, 12, 16, 20, 22 and 24. Each side has 4D tile count side^4 and 64 logical nodes per tile. The byte state+input payload crosses from 256 KiB at side 8 through about 21 MiB at side 24, spanning the i5-10400's L3 capacity.

## Scope

- The GF(16) coefficient field is deterministic and heterogeneous, not learned.
- The workload remains a CPU microbenchmark, not a full neural-network expert or LLM layer.
- The resident packed result excludes conversion; the end-to-end result includes conversion.
- GitHub and local PC cache capacities may differ. The local Windows run is the meaningful result for the i5-10400.


## Native Windows MSVC validation

Workflow run #249 compiled and passed Pass38 on the hosted Windows runner with AVX2 available. The runner reported 16 logical processors, L1 data 32 KiB, L2 512 KiB and L3 32 MiB.

Smoke case: side 2 (16 tiles, 1,024 logical nodes), two iterations:
- AVX2 weighted byte recurrence: 0.0283 ms.
- Resident bit-sliced weighted recurrence: 0.0025 ms.
- AVX2 pack + weighted bit-sliced recurrence + SWAR unpack: 0.0034 ms.
- Exact output match across all three paths.

For this smoke case, the conversion-inclusive packed route measured 8.32× faster than the AVX2 byte path. The sample is small and hosted; treat it as a correctness/initial feasibility result, not as the target i5-10400 benchmark. The larger tile sweep in the Windows launcher is the relevant next measurement.
