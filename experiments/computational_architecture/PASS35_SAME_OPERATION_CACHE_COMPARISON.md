# Pass 35 — Same-operation byte / AVX2 / bit-sliced cache comparison

## Purpose

Pass34 measured a four-plane transform but did not compare it with byte-per-node alternatives. Pass35 applies the same four-bit Boolean transform to the same logical input symbols using:

1. Scalar byte-per-node code.
2. Explicit AVX2 byte-per-node code (32 nodes per 256-bit vector).
3. Four-plane bit-sliced code (64 nodes per four 64-bit words).

The four-bit symbols are 16-state logical values. They are not IEEE FP4 floating-point numbers.

## Identical transform

For each symbol, split v into bits a,b,c,d and compute:

q0 = a XOR b XOR d
q1 = b XOR c XOR (a AND d)
q2 = c XOR d XOR (a AND b)
q3 = d XOR a XOR (b AND c)

All three implementations calculate exactly this map, in-place, for the same number of rounds. Each path is compared byte-for-byte with a scalar oracle before its timings are accepted.

## Representations and accounting

For N logical nodes:
- Scalar and AVX2 payload: N bytes.
- Bit-sliced payload: 4 * ceil(N/64) * 8 bytes, approximately N/2 bytes.

The bit-sliced implementation therefore has an inherent twofold payload reduction for this layout. This is not a claim of lossless compression: it is a different arrangement of the same four Boolean planes.

## Timing protocol

- One process, same deterministic initial symbols, same round count and exact transform.
- Warm-up before samples; order rotates among the four measured paths.
- Median of interleaved samples is reported.
- State copying/reset and output checksumming occur outside the timed interval.
- bitsliced_kernel_ms excludes conversion because the state is already in plane form.
- bitsliced_e2e_ms includes byte-to-plane encoding, all transform rounds, and plane-to-byte decoding.
- Allocation and initial deterministic data generation are outside timed intervals.
- AVX2 is explicit; automatic compiler vectorization is disabled for the scalar reference and the translation unit.

This separates steady-state representation performance from one-shot conversion cost. For a workload that repeatedly operates on bit planes, the kernel-only result is relevant. For a workload that converts every time, use the end-to-end result.

## Working-set sweep

The full benchmark tests byte payloads of 16 KiB, 32 KiB, 64 KiB, 256 KiB, 1 MiB, 4 MiB, 16 MiB, 64 MiB and 128 MiB. Bit-plane payload is shown separately because the compressed representation occupies about half as many bytes.

Use the reported L1/L2/L3 capacities as context, not as guaranteed private capacity. Other processes and cores share parts of the hierarchy. The results do not use hardware performance counters and do not prove cache-miss counts.

## Run locally on Windows

From an x64 Native Tools Command Prompt for Visual Studio or a MinGW-w64 terminal, run:

run_fp4_same_operation_cache_compare_windows.bat

The MSVC path uses /arch:AVX2; the scalar reference loop has an MSVC loop-level no-vector directive. The MinGW path uses -mavx2 -fno-tree-vectorize -fno-tree-slp-vectorize. The i5-10400 supports AVX2. The executable also checks CPU/OS AVX2 availability before running.

The default uses four rounds and five repeats. Save results with:

fp4_same_operation_cache_compare.exe --rounds 4 --repeats 5 > pass35_results.txt

## Interpretation limits

- This is an isolated Boolean-kernel microbenchmark, not a neural-network layer or the weighted 4D lattice.
- It compares a scalar byte loop, explicit AVX2 byte implementation and four-plane uint64 bit-sliced implementation. Different compiler versions and CPU microarchitectures can change rankings.
- Kernel-only bit-sliced timings omit representation conversion; end-to-end bit-sliced timings include it.
- The AVX2 code is compiled explicitly and guarded by a runtime CPU/OS feature check. The Windows launcher targets AVX2-capable x64 systems.
- Do not extrapolate GitHub-hosted Xeon results to the local i5-10400. The local launcher is intended to collect that machine's actual result.


## Pass35 Windows MSVC smoke evidence

The native Windows MSVC job passed on the hosted Windows runner (run 240). It reported AVX2 enabled, L1 data 48 KiB, L2 1 MiB and L3 32 MiB. All nine smoke sizes matched exactly.

At 256 KiB byte-state size (262,144 nodes, two transform rounds), the measurements were:
- AVX2 byte transform: 0.0281 ms.
- Resident bit-sliced transform: 0.0101 ms (about 2.78× faster).
- Bit-sliced encode + transform + decode: 5.8298 ms (about 208× slower than AVX2).

This is a hosted Windows validation machine, not the i5-10400. The key finding is nevertheless clear for this implementation: scalar bit-plane conversion dominates the otherwise fast resident bit-sliced kernel. Pass36 targets that conversion cost.

