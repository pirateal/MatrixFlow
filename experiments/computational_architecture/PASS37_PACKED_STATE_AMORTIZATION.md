# Pass 37 — Packed-State Amortization and Break-Even

## Question

Pass36 made bit-plane entry and exit much faster, but for a short run the conversion-inclusive path still lost to AVX2 byte processing. Pass37 measures the crossover as a packed state is reused across more recurrent operations.

## Compared paths

For each working set and recurrence count:

1. AVX2 byte path: reset byte input, execute the same four-bit nonlinear transform R times.
2. Bit-sliced resident path: reset a prepacked initial bit-plane state outside the timed interval, execute R packed rounds, then decode outside timing. This isolates the resident kernel.
3. Packed end-to-end path: AVX2 pack once, execute R bit-sliced rounds, SWAR unpack once. Both conversions are included in the timed interval.

All outputs are checked byte-for-byte against the same scalar oracle. Input generation, allocations, reset copies, and validation checksums are outside the timed intervals. Samples are warmed, interleaved, and summarized by median.

## Output

The avx2_over_pack_once_e2e ratio is greater than 1 when keeping state packed for the full recurrence beats AVX2 byte execution for that workload. The first recurrence count with a ratio above 1 is reported as PASS37_BREAK_EVEN for each working-set size. A not_reached result means the packed route did not cross over within the tested iteration range.

## Scope and limits

- This is a one-thread logic-kernel experiment, not an LLM or weighted 4D lattice benchmark.
- The four-bit transform is the same Boolean mixing map used in Pass35/36, not IEEE FP4 arithmetic.
- The resident timing excludes conversion; the pack-once end-to-end timing includes both conversions.
- Results are specific to CPU, compiler, and working set. Use the local Windows run for the i5-10400.


## Native Windows MSVC smoke validation

Workflow run #247 compiled and passed the Pass37 smoke matrix with MSVC. It checked 1,024, 4,096 and 16,384 nodes at 1, 2, 4 and 8 rounds, with exact output equality in every case. The packed end-to-end path did not break even within eight rounds for these smoke sizes. This is a correctness smoke result on a hosted Windows runner, not the production break-even sweep and not the i5-10400.
