# MatrixFlow 20-Node Fast-Cache Compute Framework — Test Plan

## The opportunity

We have demonstrated a repeatable way to recruit **20 simultaneous Intel Xeon 6975P-C runner VMs**, each exposing **480 MiB of L3**. The arithmetic sum is **9.375 GiB of VM-visible L3**.

The important architectural insight is to treat these as **20 independent fast-memory compute islands**, not as one 9.375 GiB unified cache. Each node should process the data that is resident in its own local cache. The network fabric should move compact FP4 tiles, metadata, and partial results only when necessary.

With 480 MiB visible L3 per node, an initial 256 MiB working-set target gives 20 × 256 MiB = 5 GiB total distributed resident data as a test target. The remaining nominal 224 MiB per node is headroom for code, indexes, metadata, and other hot data. This is a starting point to test, not an assertion that all 256 MiB will remain resident.

### Why this is interesting for MatrixFlow FP4

At two 4-bit values per byte, a 256 MiB packed working set can represent **536,870,912 FP4 values per node**. Across 20 nodes, the 5 GiB test target is equivalent to **10,737,418,240 packed FP4 values** before tile metadata, lookup tables, code, and other state are accounted for.

For a plain 32×32 FP4 tile, the packed payload is 512 bytes. Theoretical raw-payload capacity is therefore 524,288 such tiles per 256 MiB node. These are capacity equivalents, not measured throughput or guaranteed cache residency.

This suggests a MatrixFlow execution model: each runner owns a large local set of packed tiles and performs several operations while those tiles remain hot. A scheduler moves tile IDs, compact operands, deltas, and partial results between nodes, rather than treating all 9.375 GiB as remotely addressable shared memory. The primary hypothesis to test is **more useful operations per byte moved**, not simply a larger aggregate cache number.

## Phase 1 — measure the memory hierarchy on all 20 nodes

Run the native cache_fp4_bench.cpp harness on every exact-match runner.

**Measurement integrity note (2026-12-28):** review of candidate 004's first uploaded report found that the v1 harness did not make several timed-loop accumulators observable to the compiler. Under -O3, this allowed sequential read, read/modify/write, random-gather and Z16/GF(2) work to be optimised away or substantially altered. Do not use those v1 rate fields as measured bandwidth/throughput. The dependent pointer-chase loop uses a volatile dependency and remains a separate measurement, while the GEMM and FP4 pack/unpack exactness checks are independent. The harness has been corrected in schema v2 with compiler barriers, checksums and sanity bounds; independent self-test run [52126342531](https://github.com/pirateal/MatrixFlow/actions/runs/52126342531) **passed**. Its artifact reports plausible bounded read/RMW/gather rates, nonzero checksums, exact FP4 round-trip, and exact tiled int4-like GEMM. This validates the v2 harness and reference paths, not target-host performance. Candidate 004 in target-cohort run [52125607105](https://github.com/pirateal/MatrixFlow/actions/runs/52125607105) checked out the older v1 revision, so its cache/FP4 rate fields must not be used. The independent circuit benchmark programs in that run have their own timing code and validation path.

Working-set sweep:

**32, 64, 128, 192, 256, 320, 384, 448, 480, 512, and 640 MiB.**

For each size, measure:

- Sequential cache-line-footprint read bandwidth, using the cache-line size discovered from Linux sysfs.
- Read/modify/write useful-payload bandwidth, reported separately from cache-line footprint so the two rates are not confused.
- Random gather throughput.
- Dependent random pointer-chase latency at 32, 128, and 256 MiB.
- Parallel read bandwidth at 1, 2, and 4 threads where the VM exposes those CPUs.

**Question to answer:** where is the cache-residency knee? The reported 480 MiB capacity is not automatically the useful application working-set limit. Find the largest stable working set before latency rises or bandwidth drops sharply.

Deliverable: 20 per-node JSON reports, median and tail distributions, per-node cache curves, and a machine ranking by measured speed rather than CPU label alone.

## Phase 2 — validate MatrixFlow FP4 and algebraic kernels locally

The benchmark harness implements reference prototypes for:

1. **FP4 nibble packing/unpacking:** two 4-bit nodes per byte, with exact round-trip comparison over 32M logical nodes.
2. **Z16 addition:** nibble-wise addition modulo 16.
3. **GF(2) operation:** nibble-wise XOR.
4. **Tiled int4-like GEMM:** deterministic values 0–15, int32 exact accumulation, 32×32 tile traversal, matrix sizes 64, 128, and 256, checked against an independent reference result.

The committed C++ harness passed its independent GitHub Actions self-test in run [52126342531](https://github.com/pirateal/MatrixFlow/actions/runs/52126342531), using schema `matrixflow.6975pc.cache-bench.v2`. This validates the benchmark code and reference results only—not performance of the production MatrixFlow engine. No valid target-host cache/FP4 performance measurements have yet been collected: run [52125607105](https://github.com/pirateal/MatrixFlow/actions/runs/52125607105) checked out the earlier v1 harness, whose affected timed-loop rates are invalid.

Next integrate the tested kernels with the actual MatrixFlow FP4/lattice implementation. The desired data layout is multidimensional rather than only symmetric 2D matrices:

**[output_cell, input_cell, local_output, local_input]**

For the 6D experiment, extend this to nested block/cell/node coordinates, preserve exact address mapping, and compare every reconstructed output with a scalar reference. Test nonlinear mixing and feedback only after the reversible baseline is correct.

## Phase 3 — build the MatrixFlow cache-aware compute island

Each node registers:

- CPU model and visible core count.
- L1/L2/L3 cache groups and sharing masks.
- Cache-latency and bandwidth curves from Phase 1.
- SIMD features and RAM headroom.
- Network RTT and throughput to the coordinator and selected peers.
- Maximum working-set size that meets the chosen latency/bandwidth bound.

The scheduler places a tile on the node that will execute it. Keep a tile's operands, intermediate FP4 state, lookup tables, and feedback state local for as many operations as possible. Do not repeatedly ship a 256 MiB tile over the network.

Proposed runtime structure:

1. **Resource registry:** 20 measured node records, not guessed hardware profiles.
2. **Lattice tile planner:** assign output/input cells and local matrix fragments to nodes.
3. **Local FP4 kernel:** unpack, transform, multiply/accumulate or apply GF(2)/Z16 operators, then re-pack.
4. **Feedback engine:** keep recurrent/nonlinear state next to the tile owner.
5. **Communication scheduler:** transmit packed inputs, deltas, and partial outputs only when needed.
6. **Integrity layer:** per-tile version, sequence number, and SHA-256/BLAKE3 or CRC validation as appropriate.
7. **Adaptive scheduler:** shift work away from slow or congested nodes based on measured latency, not nominal cache size.

## Phase 4 — measure communication separately from cache

Run a transport ladder:

- 4-node correctness baseline.
- 8-node star.
- 16-node star.
- 20-node star.
- 20-node selected all-to-all only after the star test is stable.

Payload sweep: 64 KiB, 1 MiB, 4 MiB, 16 MiB, then 64 MiB.

Record per-edge RTT, connection setup, raw bytes, end-to-end goodput, queue time, CPU time spent in checksums, retries, fanout, and p50/p95/p99 transfer latency.

Start with the existing authenticated reverse-tunnel/Chisel bridge and a single coordinator/relay. The existing GitHub artifact exchange is a correctness and store-and-forward baseline, not a direct network throughput result. Do not call remote L3 access: data is transported over the network, not accessed as another machine's local cache.

## Phase 5 — distributed MatrixFlow tile scaling

Use a deterministic GEMM/tensor-contraction workload and compare:

**1, 2, 4, 8, 16, and 20 workers.**

Run both:

- **Strong scaling:** fixed total problem size, increase the worker count.
- **Weak scaling:** keep per-worker tile size fixed, increase total problem size with worker count.

Report:

- Exact output match to serial reference.
- Compute time, transfer time, scheduling time, and total wall time separately.
- Useful operations/s and packed bytes/s.
- Speedup = single-worker time / N-worker time.
- Parallel efficiency = speedup / worker count.
- Data replication and network overhead.

Do not claim 20× speedup from 20 cache domains. A fast local L3 can improve local tile execution; inter-node data movement may still dominate.

## Phase 6 — MoE and LLM experiment

Start with a synthetic top-k MoE so routing, packing, and aggregation are fully controlled. Assign experts or expert blocks to node-local cache partitions; route token batches to owner nodes; run local FP4 tile kernels; return compact outputs and merge them.

Then evaluate a small Hugging Face MoE checkpoint already covered by the MatrixFlow expert-axis work. Measure:

- Tokens/s and time-to-first-token.
- Expert-cache hit/locality rate.
- Bytes transferred per generated token.
- Router time, expert compute time, and merge time.
- Numerical agreement against a single-node reference.
- Quality/perplexity or task-score change if any quantization or approximation is enabled.

A 480 MiB cache does not hold an entire modern model. The hypothesis is that a routed active expert block, lookup structure, or tile working set can stay hot locally. Prove this with traces before designing around it.

## Proposed acceptance gates

| Gate | Pass condition |
|---|---|
| Hardware identity | 20 live exact 6975P-C / 480 MiB reports, 20 distinct runner IDs |
| Cache curve | Per-node curve complete for all requested sizes; stable residency knee identified |
| FP4 integrity | 32M-node pack/unpack round trip has zero mismatches |
| Algebra kernels | Z16/GF(2) deterministic outputs match the reference |
| Tile GEMM | All tested matrix sizes match exact int32 reference |
| Communication | Every tested edge passes length and digest verification |
| Distributed scaling | Correctness preserved; compute/network/scheduling times reported separately |
| MoE | Same model outputs within defined tolerance; tokens/s and network bytes/token reported |

## Suggested order

1. Full 20-node local cache/FP4 benchmark.
2. Per-node ranking and cache-knee report.
3. Four-node authenticated live transport.
4. Twenty-node star transport and small tile exchange.
5. Distributed 2D/4D/6D MatrixFlow tile operations.
6. Synthetic MoE, then real expert weights.

This gives us a measured foundation for a MatrixFlow CPU-first computational framework. The objective is not to pretend 20 local caches are one large cache; it is to keep computation close to the data, use FP4/lattice operations to reduce working-set and transfer size where correctness allows, and schedule tiles across all 20 independent memory domains.


## Phase 7 — cache-resident virtual circuit replication

The MatrixFlow chip catalog's ALU, matrix memory, logic synthesis, virtualization and scheduler concepts now have a concrete native software benchmark: [MatrixFlow Cache-Resident Virtual Circuit Fabric](MATRIXFLOW_CACHE_CIRCUIT_FABRIC.md).

The native circuit family now contains three exact-reference implementations:

1. [ICRB isolated ALU population](../experiments/circuit_replication/matrix_circuit_replication.cpp): 64 independent 4-bit ALUs per bit-plane word, ADD-with-carry, XOR, AND and OR.
2. [Stateful ALU/register-bank/ALU pipeline](../experiments/circuit_replication/matrix_pipeline_benchmark.cpp): independent per-lane stage opcodes and register selectors, with explicit same-cycle read-after-write behavior.
3. [Recurrent two-ALU feedback circuit](../experiments/circuit_replication/matrix_feedback_benchmark.cpp): two sequential register writes per tick, four registers per lane, defined write conflicts and inter-tick state feedback.

All three pass GitHub CI on the scalar-equivalence path. The feedback suite checks all 256 source/destination selector combinations and 65,536 seeded lanes over 32 consecutive state ticks. GitHub-hosted quick benchmarks completed with exact checksums; those results are representation-level baselines, not target Xeon measurements. See the [circuit fabric engineering record](MATRIXFLOW_CACHE_CIRCUIT_FABRIC.md).

**Exact-target acquisition and circuit testing are running in** [workflow 52125607105](https://github.com/pirateal/MatrixFlow/actions/runs/52125607105). Its 256-candidate matrix is configured for up to 20 parallel jobs and requires Intel Xeon 6975P-C with exactly 480 MiB of guest-visible L3. Each exact match compiles and correctness-tests all three circuit programs before a full 16–512 MiB working-set sweep. At the latest audit, four exact matches had been identified: candidates 004, 006, 009 and 018. Candidate 004's 35-minute job limit cancelled its final recurrent-feedback sweep after its ALU and stateful-pipeline sweeps had completed; candidates 006, 009 and 018 were still running their full sweeps. Across the full 256-job matrix, 18 jobs had completed without matching the target, one exact-match job was cancelled, three exact-match jobs were active and 234 jobs remained queued. Candidate 004's job log preserves exact ALU and pipeline measurements, but the packaging/upload steps were skipped, so this is partial log evidence rather than a completed per-host artifact. The workflow's 35-minute timeout must be raised or the benchmark stages split before claiming full target-host completion.

This is **virtual logical circuit replication**, not physical transistor replication. Requested working-set sizes are allocations, not proof of cache residency or dedicated physical cache ownership.

Next work:

1. Collect exact-target per-host reports and verify distinct runner IDs, CPU model, visible L3 and completion.
2. Compare per-node ICRB, pipeline and feedback throughput with the cache/FP4 curves; identify the practical L3 working-set knee rather than assuming all 480 MiB is usable.
3. Correlate throughput with hardware counters and dependent-load latency where the hosted VM exposes them; report unavailable counters rather than infer cache residency.
4. Lower richer FP4, GF(2), Z16 and multidimensional MatrixFlow structures into the circuit template.
5. Test distributed circuit-tile ownership and compact dependency transfers on four hosts before scaling toward 20.


## 2026-12-28 status update — target circuit run and v2 harness

The corrected cache/FP4 benchmark self-test [52126342531](https://github.com/pirateal/MatrixFlow/actions/runs/52126342531) passed. Its report confirmed the v2 schema, observable checksums, sane measured-rate bounds, zero FP4 round-trip mismatches and exact tiled GEMM results for 64, 128 and 256 dimensions.

The exact-target circuit cohort [52125607105](https://github.com/pirateal/MatrixFlow/actions/runs/52125607105) qualified four distinct Xeon runner IDs (004, 006, 009 and 018). Candidate 004 completed the ALU and pipeline full sweeps; the feedback sweep was cut short at the workflow's 35-minute timeout, so the host report was not packaged. The retained 480 MiB log points are 8.796B ALU evaluations/s (87.33× the scalar reference) and 1.659B pipeline evaluations/s (140.52× the scalar reference). They are software bit-sliced-vs-scalar figures and do not establish L3 residency.

Candidates 006, 009 and 018 were in progress at the latest check. The next workflow revision must raise the job timeout so all three circuit families can finish and upload complete per-host evidence. No second 20-worker cohort should be started until the current run releases its runners.
## Final outcome — user-cancelled cohort, 2026-12-28

The user cancelled cohort [52125607105](https://github.com/pirateal/MatrixFlow/actions/runs/52125607105) because the full test was taking too long. The cancellation is complete: all 256 jobs are terminal, with **zero queued and zero running**. GitHub reports 36 jobs successful and 220 cancelled; the successful jobs include non-matching candidate probes, so this is not 36 target hosts.

Eight separate candidate jobs produced exact Xeon 6975P-C / 480 MiB L3 qualification artifacts: 004, 006, 009, 018, 033, 038, 040 and 043. Each candidate job used a distinct GitHub runner ID, and all eight completed compilation and the three circuit self-tests. Candidate 004's circuit run had already reached the former 35-minute timeout before the overall cohort was cancelled.

Four qualified hosts (004, 006, 009, 018) completed the full ALU and ALU/register-pipeline 16–512 MiB sweeps with exact checksums. Their recurrent-feedback full sweeps were interrupted before completion. The other four qualified hosts (033, 038, 040, 043) completed qualification, benchmark compilation and circuit self-tests, but their full circuit performance sweeps did not run to completion.

The per-host logs are retained with the GitHub Actions run. The combined circuit-report packaging step did not execute on these cancelled jobs, so do not treat the log results as uploaded validated per-host reports. The original 120-minute timeout correction remains in the workflow for a future explicitly requested full run, but the manual dispatch now defaults to `quick=true` so the next run is a short smoke profile unless full mode is deliberately selected.

Next test strategy: start with 1–2 exact-match workers, run only the quick 1/4/16/32 MiB profile, verify report upload and elapsed time, then expand the worker count or working-set sizes in separate stages. Do not automatically launch the 256-candidate full cohort.

## 2026-12-28 — packed FP4 circuit integration

A new CPU-first bridge is implemented in `experiments/circuit_replication/matrixflow_fp4_circuit_bridge.cpp`, sharing the common 64-lane ALU in `matrixflow_bitplane_alu.hpp` with the original ICRB. Its local strict build and correctness suite pass, covering all 16 FP4 values, odd counts, the complete 16×16 input-pair truth table for Z16/GF(2), and exact reconstruction of 65,539 random values. The quick benchmark currently measures about 31–33M nodes/s for the end-to-end bit-plane bridge versus 225–233M/s for the scalar packed reference. This identifies packing/plane conversion and immediate reconstruction as the current bottleneck. Next step: keep data in bit-plane form across multiple operations and compare equivalent fused operation chains; do not interpret this baseline as an acceleration claim.
