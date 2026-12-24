# Pass 36 — AVX2 Bit-Plane Transpose and SWAR Unpack

## Motivation from Pass35

Pass35 showed that the resident bit-sliced transform can be faster than AVX2 byte execution, but its scalar conversion path was far too expensive. The Windows-hosted MSVC smoke run on 24 December 2026 showed the conversion-inclusive bit-sliced path substantially slower than AVX2 byte execution even for a 256 KiB byte state. That is the correct engineering conclusion: a dense bit-plane representation is only useful end-to-end when entry and exit conversion are efficient or amortized across many recurrent operations.

## New conversion path

For each 64-node block, four bit planes store one bit from each of 64 four-bit symbols.

### AVX2 pack

Two 32-byte AVX2 loads cover 64 byte-valued nibbles. For each bit position, a 16-bit-lane shift moves that bit to the sign position of each byte; \`_mm256_movemask_epi8\` extracts 32 bits in parallel. Two 32-bit masks form one 64-bit plane word.

The shift amount is instantiated as a template constant so MSVC and GCC can encode the immediate shift instruction.

### SWAR unpack

The decoder processes eight nodes at once. A three-stage shift/mask "bit spread" places eight source bits into the low bit of eight output bytes. Four expanded planes are OR-combined at bit positions 0–3 and written as one 64-bit result. An exact scalar tail handles incomplete blocks.

## Correctness

- The original Pass35 scalar packer is the reference.
- AVX2 packed planes must match the scalar packed planes exactly.
- The SWAR decoder and the original scalar decoder must both reproduce the same byte-per-node symbols.
- The bit-sliced recurrence output must match the scalar byte oracle.
- Smoke cases include partial-block tails and a range of working-set sizes.

## Measurement

Pass36 separates seven measurements:
- scalar pack versus AVX2 pack,
- scalar unpack versus SWAR unpack,
- explicit AVX2 byte transform,
- bit-sliced recurrence with the original scalar conversions,
- bit-sliced recurrence with AVX2 pack and SWAR unpack.

The same input, transform, iteration count, and bit-plane recurrence are used. Timings are warmed and interleaved, with median samples. Allocation and initial symbol generation remain outside the timed path. Conversion-inclusive timings include both packing and unpacking.

## Limits

- This is a four-bit Boolean logic transform, not IEEE FP4 arithmetic or the full weighted 4D lattice.
- AVX2 pack assumes the input byte values contain logical nibbles 0..15.
- The SWAR unpacker is scalar 64-bit arithmetic, not a hardware bit-deposit instruction.
- This is a one-thread CPU microbenchmark; no universal speedup is claimed.
- Cache sizes are reported context, not a precise cache-miss measurement.


## Native Windows MSVC validation

The Windows MSVC job in workflow run #244 passed both compilation and the smoke matrix. Seven partial-block cases (1, 7, 63, 64, 65, 127, 129 nodes) passed exact packed-plane and decoded-output checks. All seven smoke working sets also matched the scalar oracle.

The hosted Windows runner reported AVX2 enabled, L1 data 48 KiB, L2 2 MiB and L3 260 MiB. At 65,536 nodes (two rounds):
- Scalar pack: 1.7099 ms; AVX2 pack: 0.0082 ms (208.5× in this run).
- Scalar unpack: 0.8507 ms; SWAR unpack: 0.0495 ms (17.2×).
- Scalar-conversion bit-sliced end-to-end: 2.4195 ms.
- AVX2-pack/SWAR-unpack bit-sliced end-to-end: 0.0571 ms (42.4× faster than the scalar-conversion route).
- AVX2 byte transform: 0.0158 ms; the optimized conversion-inclusive bit-sliced path was still 3.6× slower at only two rounds.

These are hosted-runner measurements, not results from the i5-10400. The large improvement over scalar conversion shows the value of a faster transpose, but the short-workload result still favours AVX2 bytes. Pass37 therefore measures the amortization break-even as packed state is reused over increasing recurrence counts.


## Pass37 hosted Windows smoke validation

Workflow run #247 compiled and ran Pass35, Pass36 and Pass37 using native MSVC with AVX2. The Pass37 smoke matrix covered 1,024, 4,096 and 16,384 nodes at 1, 2, 4 and 8 rounds. Every row matched exactly. The packed end-to-end path did not break even by eight rounds for any of these small smoke cases. This is only a smoke-test finding on the hosted Windows runner; it is not the production-size break-even result or an i5-10400 result.

