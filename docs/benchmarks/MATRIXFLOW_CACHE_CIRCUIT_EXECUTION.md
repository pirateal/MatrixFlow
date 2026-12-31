# MatrixFlow Cache-Resident Circuit Execution Test

## Correct architecture

This test uses the existing MatrixFlow Integrated Circuit Replication Benchmark (ICRB), not merely a large input array. The computational fabric is represented as 64-way bit-sliced circuit words. Each aligned 128-byte `CircuitWord` contains input planes, opcode planes, result planes and carry state for 64 independent 4-bit ALUs. Circuit topology and the Boolean evaluation kernel are shared and executed across those lanes. The benchmark also checks a connected two-stage ALU cascade.

The circuit population is built before timed execution. It is then evaluated repeatedly in place, reusing the same matrix-resident state across passes. Working sets are swept from 16 MiB through 512 MiB, including the 480 MiB L3 target. This is the intended cache-resident circuit experiment.

## Round-robin acquisition

Four independent Ubuntu x86-64 candidates are requested concurrently. The existing Cache Hunter acquisition script inspects each candidate and qualifies exact Intel Xeon 6975P-C / 480 MiB visible L3 matches. Non-matches do not enter the benchmark. Each match records cache topology and is pinned to one allowed CPU for local execution. Runner assignment is ephemeral; every run reacquires the hardware.

## Measurements

- MatrixFlow bit-sliced circuit evaluations per second.
- Scalar lane-by-lane reference throughput on the same input and host.
- Median timing over five repeats with alternating execution order.
- Compiler vectorization diagnostics and representative AVX/AVX-512 instruction disassembly.
- Linux perf counters where the hosted runner permits access: cycles, instructions, cache references/misses, and L1 data-cache loads/misses. Counter denial or unsupported events are recorded as unavailable rather than treated as zero.
- Full correctness verification of outputs after both implementations.
- Working-set sizes below, near and above the 480 MiB L3 target.
- SHA256d cache working-set sweep on the same acquired host after the circuit test.

The SHA256d run is a second workload, not evidence that the ALU fabric itself computes SHA256d. It allows us to compare hash throughput on the same high-cache hardware after validating the circuit-resident execution path.

## Cache interpretation

CPU cache is hardware-managed. Software cannot directly reserve or lock L3 lines. The benchmark creates a persistent circuit data population, repeatedly executes it in place, and measures the cache-size knee. The working-set size includes the full circuit words (input, opcode, output and carry planes), not just the nonce input. Actual residency still requires cache-counter evidence; the 480 MiB label is a capacity target, not proof every byte stays resident. The next run captures Linux perf counters when permitted, plus compiler vectorization reports and disassembly. The current perf wrapper measures the whole benchmark process (bit-sliced and scalar sections together), so its counters are diagnostic, not yet per-kernel attribution.

The 128-byte circuit word holds 64 ALU instances, or 2 bytes per logical circuit instance. At 480 MiB the active population is approximately 251.7 million circuit instances. This is a large working set and the full sweep may be compute-intensive; the workflow has a 120-minute timeout.

## Correctness

The circuit self-test exhaustively covers all 1,024 4-bit ALU input/opcode combinations, 65,536 randomized circuit lanes and a two-stage ALU cascade. The benchmark validates the entire working set after scalar and bit-sliced execution. The subsequent SHA256d test checks each output against OpenSSL and the Bitcoin genesis vector.

## Scope and limitations

This is a software-emulated virtual circuit fabric using ordinary CPU instructions. It does not fabricate physical circuits or alter CPU clocks. L3 is local to each worker; aggregate L3 across workers is not a unified memory or cache. The experiment compares the MatrixFlow bit-sliced circuit with its scalar reference; that scalar path is not a vendor-optimized SIMD competitor.
