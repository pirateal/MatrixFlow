# S60 Architecture-Specific Research Plan

## Decision

Treat x86-64 and ARM64 as independent optimization targets, not as two implementations that must share one fastest representation. Keep the arithmetic semantics and correctness suite common; allow kernels, tile sizes, data layouts and benchmark priorities to differ by architecture.

The work remains on `matrixflow-babylonian-s60-v1`. No changes to `main`.

## What the current evidence says

- ARM64: the six-plane S60 pipeline, including byte-to-plane and plane-to-byte conversion, measured 1.34–1.63x faster than the byte-digit chain at 64–128 dependent stages in the corrected hosted run.
- x86-64: the same end-to-end six-plane pipeline remained slower (0.61–0.89x scalar/native ratio in that run).
- These results are workload- and runner-specific. They do not establish a general S60 advantage or a universal ARM advantage.
- The existing MCCE cache planner and FP4 bridge should be reused. Do not create a second cache engine or a second Boolean fabric.

## Track A — x86-64 large-cache research

Primary hypothesis: large shared/private cache capacity and x86 SIMD/bit-manipulation capabilities may favor cache-resident tiles and fused operations over a full-array six-plane conversion.

1. Record CPU model, microcode, topology, cache sizes/levels/sharing, SIMD features, compiler and flags on every run.
2. Size working sets relative to detected L1/L2/L3 capacities, rather than relying only on fixed 256 KiB–64 MiB sizes. Include below-L1, around-L1, around-L2, around-L3, and above-L3 cases where practical.
3. Reuse the MCCE tile planner; sweep tile sizes around cache boundaries and compare flat, nested blocked, lattice and fused-tile execution.
4. Compare byte S60, native six-plane S60, and conventional binary fixed-width arithmetic with identical input/output boundaries and exact semantics.
5. Investigate x86-specific kernels only after the baseline isolates whether the bottleneck is conversion, memory traffic, carry logic, or instruction throughput.

Success criterion: a repeatable improvement over the best conventional and byte-S60 baselines on at least two fresh x86 runner allocations, with exact correctness and conversion costs included.

## Track B — ARM64 bit-plane research

Primary hypothesis: ARM64's available scalar/bitwise instruction mix and memory behavior make persistent bit planes attractive for sufficiently long dependent chains.

1. Preserve the six-plane representation across a whole operation chain; avoid repeated transposes.
2. Add a fair binary fixed-width chain baseline, with the same stages, data, carry semantics and conversion boundary.
3. Sweep chain lengths beyond 128 stages and measure the break-even point, including short chains where conversion dominates.
4. Sweep word/tile grouping and cache-resident working sets using the existing MCCE planner.
5. Test fused S60 operations and an FP4 truth-table bridge, but keep each kernel independently correctness-gated.
6. Repeat on multiple fresh ARM64 allocations and report median plus spread, not just the best run.

Success criterion: repeatable end-to-end advantage over both byte S60 and conventional binary for a clearly defined workload class, across at least two fresh ARM64 allocations.

## Track C — heterogeneous x86 + ARM execution

Do not begin by splitting every arithmetic operation across machines. First qualify each architecture's local kernels and measure transfer overhead.

1. Define a common, versioned S60 task/result format with explicit digit order, carry semantics, shape, checksum and kernel identity.
2. Use the existing MatrixFlow authenticated networking fabric and routing; do not introduce Tailscale or a replacement network.
3. Benchmark local execution versus remote execution including serialization, transfer, queueing and result verification.
4. Route coarse independent tiles to the architecture that benchmarks best for that kernel. Keep dependent chains local unless transfer costs are demonstrably amortized.
5. Add failure/retry and deterministic result checks only after the simple routed benchmark is stable.

Success criterion: heterogeneous routing improves wall-clock completion time for a real workload after all communication and coordination costs are included.

## Required benchmark discipline

- Correctness before timing; exhaustive digit/carry tests where the state space is bounded.
- Same inputs, outputs, overflow/carry behavior and conversion boundaries for competing representations.
- Warm-up plus repeated samples; report median and dispersion.
- Preserve raw JSONL, runner metadata, compiler flags and workflow run identifiers as artifacts.
- Distinguish compute-only resident-layout numbers from end-to-end numbers.
- Do not generalize from one runner allocation.
- Never declare a representation the default based on one microbenchmark.

## Immediate next implementation

Build a matched conventional-binary baseline for the existing 2–128-stage pipeline, then split the hosted benchmark execution into architecture-focused jobs:

- x86-64 job: cache topology-relative tile sweep and conventional-vs-S60 representation comparison.
- ARM64 job: longer six-plane chains, break-even sweep, and conventional-vs-S60 comparison.

Keep the existing shared correctness suite and common result schema. The two jobs may use different benchmark parameters and kernels, but must emit comparable metadata and correctness records.
 
## Phase 9 — x86 large-working-set long chains

The repeat MCCE results show native planes remain slower than flat scalar at 256 KiB–16 MiB on the tested x86 allocation, but are faster at 64 MiB (above its detected 32 MiB shared L3). The standard pipeline also reached a small end-to-end win at 64 MiB and 128 stages. This motivates a bounded x86-only follow-up rather than assuming the ARM profile transfers to x86.

- New compile profile: `S60_X86_LONG_CHAIN`.
- Working sets: 64 MiB and 128 MiB per digit array, both above the measured 32 MiB L3.
- Chain lengths: 128, 256 and 512 dependent stages.
- The native path includes byte-to-plane and plane-to-byte conversion.
- Three timed repetitions, exact output/carry verification, and runner/cache metadata are retained as artifacts.
- No global kernel default is changed. The result determines whether x86 has a useful long-chain, above-L3 niche and where its end-to-end break-even lies.
 
## Phase 10 — conservative architecture-aware policy

Added `experiments/babylonian_s60/s60_dispatch.h` and `test_dispatch.c`. The planner consumes architecture, per-array working-set size, chain length and L1/L2/L3 capacities. It currently recognizes only the benchmark-supported workload regions:

- ARM64 persistent six-plane candidate: chain length >=128 and per-array data fits a sufficiently large L2.
- x86-64 cache-tiled binary candidate: chain length <=8 and working set is between L2 and L3, with at least 256 KiB L2.
- Portable flat-binary fallback for all other and unknown cases.

This is a policy/planning API, not yet a complete runtime kernel dispatcher. It avoids selecting unqualified implementations and does not change any existing benchmark's execution path. Ten boundary cases are compiled and run on both x86-64 and ARM64 CI jobs. The next engineering step is to expose the proven kernels behind stable function interfaces, then let this plan invoke them while preserving exact output/carry checks.

