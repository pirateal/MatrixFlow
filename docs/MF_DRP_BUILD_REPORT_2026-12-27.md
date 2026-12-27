# MatrixFlow Distributed Reconfigurable Processor — Build Report
**Date:** 27 December 2026  
**Branch:** \`mf-avx2-communication-unit\`  
**Project:** \`pirateal/MatrixFlow\`

## Executive result

The MF-DRP prototype now has three independently testable pieces:

1. A reversible FP4 logic cell and a deterministic INT4 matrix tile.
2. A programmable graph runtime for 2D FP4 lattice operations, with scalar and hybrid AVX2 execution paths.
3. A separate typed arithmetic graph runtime that exercises FP4 input, INT4 arithmetic, branching, joining and reduction.

Most importantly, the four-host MatrixFlow tile test has now passed with **four selected shard computations running concurrently on four distinct x86 runner machines**. The coordinator measured an overlap of **2.155884663 seconds** between the four selected worker intervals, then verified the combined output exactly against the serial reference.

The row-sharded 2D FP4 lattice graph has also passed hosted validation: four distinct candidate machines supplied row partitions and the coordinator reconstructed the complete output with exact halo and serial-reference checks. This is a distributed correctness proof; the selected graph-shard intervals did not overlap in that run.

## 1. What is implemented

### FP4 reversible logic cell

Source: \`experiments/mf_drp/mf_drp.cpp\`

The four-symbol FP4 cell applies a triangular nonlinear transform over four 4-bit values. Its inverse reconstructs the source symbols.

Validation exhaustively checks:
- All 65,536 possible four-nibble inputs.
- Exact forward/inverse reconstruction.
- All 65,536 outputs are unique.

The test establishes a reversible mapping. It does not by itself establish compression, information amplification or a performance improvement.

### INT4 matrix tile and worker

The reference tile:
- Builds a deterministic 512-element FP4 input.
- Applies the nonlinear four-nibble transform.
- Interprets transformed nibbles as signed INT4 values.
- Multiplies by deterministic signed INT4 coefficients.
- Accumulates into 64-bit partial sums.

Each of four logical shards processes one quarter of the input columns for all 512 output rows. Per-shard files include the shard identity, row values and a checksum.

The worker now accepts an optional bounded execution duration. It can repeatedly execute its actual FP4-input/INT4-coefficient tile for 30 seconds and preserve the exact final partial result for the coordinator.

### 2D FP4 lattice graph runtime

Source: \`experiments/mf_drp/mf_drp_graph.cpp\`  
Descriptor: \`experiments/mf_drp/graphs/demo.mfg\`  
Format: \`MFLATTICE 1\`

The 16×32 demo graph deliberately lists nodes out of dependency order. The runtime resolves a topological schedule and executes eight stages covering:
- Reversible four-nibble FP4 transformation.
- Wrapped right/down neighbour mixing.
- Transpose operations.
- Constant XOR and modular add.
- Branch addition and final XOR recombination.

The output is a 32×16 tensor containing 512 FP4 values.

The AVX2-hybrid build uses 256-bit operations for constant XOR, constant add, elementwise XOR and elementwise add. The nonlinear FP4 transform, 2D stencil and transpose remain scalar. This prototype stores one FP4 value per byte; it is not yet a packed two-nibbles-per-byte format.

### Typed arithmetic graph runtime

Source: \`experiments/mf_drp_graph/mf_graph.cpp\`  
Example: \`experiments/mf_drp_graph/examples/fp4_fanout_reduce.mfg\`  
Format: \`MFGRAPH 1\`

This is a separate seven-node typed arithmetic graph. It tests packed FP4 input, nonlinear four-nibble mapping, signed-INT4 unpacking and multiplication, two arithmetic branches, an INT32 join and a checked INT64 reduction.

The graph self-test compares the result to an independent scalar oracle and verifies that an invalid forward dependency is rejected. The example result is \`-3585\`, checksum \`14296769516952327481\`.

The \`MFGRAPH\` and \`MFLATTICE\` descriptor grammars are deliberately separate at this stage. They are not yet one unified compiler or intermediate representation.

## 2. Validated four-host MatrixFlow execution

<badge color="success">PASS</badge> [GitHub Actions run #52057593935](https://github.com/pirateal/MatrixFlow/actions/runs/52057593935)

Twelve candidate runner jobs measured their CPU/cache topology and executed four candidate shard processes concurrently. The coordinator selected four distinct high-cache runner jobs and assembled one shard from each.

| Logical shard | Candidate | CPU model reported by runner | Reported L3 | Effective read benchmark |
|---:|---:|---|---:|---:|
| 0 | 9 | Intel Xeon 6975P-C | 480 MiB | 17.124 GB/s |
| 1 | 7 | Intel Xeon Platinum 8573C | 260 MiB | 11.882 GB/s |
| 2 | 4 | Intel Xeon Platinum 8573C | 260 MiB | 12.201 GB/s |
| 3 | 2 | Intel Xeon Platinum 8573C | 260 MiB | 13.185 GB/s |

Each selected runner exposed four CPUs to its job. The four selected L3 capacities total **1,260 MiB (1.2305 GiB)** across four separate cache domains.

Each worker process executed its designated shard for approximately 30 seconds. The candidate logs show between 31,520 and 42,068 passes for the selected shard processes. The four selected start/finish intervals overlapped by **2,155,884,663 ns (2.156 s)** in this run. A second validated run, [#52057635865](https://github.com/pirateal/MatrixFlow/actions/runs/52057635865), selected three 480 MiB-L3 hosts and one 260 MiB-L3 host and measured **22.327 seconds** of overlap. The coordinator emitted:

\`\`\`text
MF_DRP_SIMULTANEOUS_SHARDS=PASS overlap_ns=2155884663
MF_DRP_DISTRIBUTED_TILE workers=4 rows=512 partial_products=262144
  fp4_cell=PASS checksums=PASS scalar_reference=EXACT
  combined_checksum=1408535668497956135 RESULT=PASS
MF_DRP_DISTRIBUTED_CIRCUIT=PASS
\`\`\`

This is the first validated simultaneous multi-host execution of the MatrixFlow tile arithmetic in this build. It proves that four distinct runner processes calculated selected partials during a common time interval and that their results reconstruct the exact serial output.

The experiment intentionally computes all four possible shard alternatives on each candidate machine before global selection. That redundancy is how the test works with ephemeral hosted runners: the coordinator cannot retain a runner and assign it a new shard after the cache ranking step. The approach proves placement and concurrent execution, but it is not yet an efficient production scheduler.

## 3. Validated graph and SIMD results

<badge color="success">PASS</badge> [GitHub Actions run #52057234267](https://github.com/pirateal/MatrixFlow/actions/runs/52057234267)

The hosted coordinator built and tested both the scalar and AVX2-hybrid versions of the 2D lattice runtime.

Both versions reported:
- 65,536 FP4 states checked.
- Permutation and inverse tests passed.
- Eight graph nodes scheduled.
- Output shape 32×16.
- Exact comparison against the independent scalar reference.
- Matching checksum: \`2188098810294502337\`.

The hosted run also selected four distinct 480 MiB-L3 candidates from five cache-qualified machines and passed the matrix-tile scalar comparison.

<badge color="success">PASS</badge> [GitHub Actions run #52057185911](https://github.com/pirateal/MatrixFlow/actions/runs/52057185911)

This earlier corrected run passed the coordinator verification after the worker result-file naming and repository checkout issues were fixed. It selected three 480 MiB caches and one 260 MiB cache.

The typed arithmetic graph was also compiled and self-tested on the candidate jobs and coordinator. It produced \`-3585\` with checksum \`14296769516952327481\`, exact scalar-oracle comparison and invalid-graph rejection.

## 4. Row-sharded 2D graph: hosted validation PASS

The lattice runtime now includes:

\`\`\`text
mf_drp_graph shard GRAPH SHARD_INDEX SHARD_COUNT OUTPUT
mf_drp_graph distributed-verify GRAPH SHARD_DIRECTORY SHARD_COUNT
\`\`\`

The first distributed prefix is:

\`\`\`text
input -> fp4_forward -> cross_mix2d
\`\`\`

Each worker produces a contiguous row partition containing its nonlinear FP4 rows, the corresponding neighbour-mixed rows and one transformed halo row. The halo provides the next row required at the lower edge of the partition; the last partition wraps to row zero to preserve the graph's toroidal boundary.

The packet records the graph-input checksum, shard index/count, global tensor dimensions, owned row range, halo row and per-section checksums. The coordinator validates packet bounds, metadata, checksums, exact row coverage and halo equality. It reassembles the two tensors, runs the remaining graph nodes and compares the final output element-for-element with the complete serial graph.

For the 16×32 demo and four row partitions, the payload is 1,024 bytes of nonlinear/mixed row values plus 128 bytes of halo values, before packet metadata and artifact packaging.

<badge color="success">PASS</badge> [GitHub Actions run #52057760515](https://github.com/pirateal/MatrixFlow/actions/runs/52057760515)

All 12 candidate jobs and the coordinator completed successfully. The coordinator selected four distinct candidate machines (three reporting 480 MiB L3 and one reporting 260 MiB L3; 1,700 MiB aggregate across four local cache domains), loaded all four row packets, verified exact row coverage and halo values, then executed the six graph-suffix nodes. The final output was 32×16 with checksum `2188098810294502337`; the log reported `halo_checks=PASS row_coverage=EXACT scalar_reference=EXACT`.

The coordinator reported `halo_exchange_bytes=128` and `logical_artifact_payload_bytes=1152` (before text encoding, headers and artifact packaging). This establishes that the 2D FP4 graph prefix was computed on four distinct candidate machines and reconstructed exactly.

**Concurrency qualification:** in this run the four selected graph-shard intervals did not overlap. The graph-distribution result is therefore a correctness/partitioning pass, not proof of simultaneous graph-node execution or a parallel speedup. The selected matrix-tile intervals in this particular run also did not overlap, although separate matrix-tile runs [#52057635865](https://github.com/pirateal/MatrixFlow/actions/runs/52057635865) and [#52057593935](https://github.com/pirateal/MatrixFlow/actions/runs/52057593935) did pass the four-host overlap test.

## 5. What this build does not yet prove

- The aggregate L3 figure is not one shared or reservable cache. Each CPU retains its own L1/L2/L3 and DRAM domains.
- Worker results are exchanged by GitHub Actions artifact store-and-forward after computation. There is no direct live peer-to-peer connection, shared memory or coherent cache fabric.
- The scheduler is still a test coordinator with redundant speculative candidate execution, not a general resource broker that accepts arbitrary jobs.
- The two graph runtimes do not yet share a typed IR or compiler.
- The lattice graph is currently 2D; full 3D/4D shape-aware graph scheduling remains future work.
- The lattice AVX2 path has correctness evidence, not a speedup measurement. Several complex graph operators still use scalar code.
- The FP4 lattice prototype currently stores one nibble in each byte. A packed two-nibbles-per-byte backend remains to be built.
- No end-to-end LLM, MoE, transformer-token or full-model throughput result has been measured.
- The 512×512 matrix tile is a functional demonstration, not a large-scale performance benchmark.

## 6. Next engineering steps

1. Expand the row-shard negative tests to cover corrupted halo data, missing rows, duplicate rows and malformed packet sections.
2. Unify the typed arithmetic graph and 2D lattice graph around one typed tensor/graph IR.
3. Add packed-nibble AVX2 operators and safe runtime CPU-feature dispatch.
4. Build a cache-aware graph partitioner that estimates compute, working-set size, data movement and synchronization cost.
5. Replace artifact relay with a direct transport experiment where the runner network permits it; measure setup and transfer costs separately.
6. Benchmark progressively larger tile and graph shapes against a tuned single-host scalar and SIMD baseline.
7. Only then map a small neural workload such as an MoE expert or transformer subgraph.

## 7. Repository links

- [MF-DRP architecture](MF_DRP_ARCHITECTURE.md)
- [2D lattice graph runtime](MF_DRP_GRAPH_RUNTIME.md)
- [FP4/INT4 worker source](../experiments/mf_drp/mf_drp.cpp)
- [2D lattice graph source](../experiments/mf_drp/mf_drp_graph.cpp)
- [2D lattice demo descriptor](../experiments/mf_drp/graphs/demo.mfg)
- [Typed arithmetic graph source](../experiments/mf_drp_graph/mf_graph.cpp)
- [Cache-fabric workflow](../.github/workflows/matrixflow-cache-fabric.yml)

## Engineering interpretation

MF-DRP has progressed beyond an architecture sketch. It has an executable FP4 logic cell, a deterministic INT4 tile, a four-host simultaneous execution proof, two graph-runtime prototypes and an AVX2-hybrid graph backend with exact output checks.

The next step is to turn those separate proofs into one general-purpose execution system: common graph IR, safe kernel dispatch, cost-aware partitioning, explicit transport and fair full-path benchmarks. Until those are measured, the prototype should be described as a correctness-validated distributed compute fabric—not as a demonstrated speedup for neural-network inference.


## First distributed 2D graph validation — PASS

Run [#52057760515](https://github.com/pirateal/MatrixFlow/actions/runs/52057760515)
completed successfully.

- All 12 candidate runner jobs completed; each compiled the lattice graph
  program and generated four possible row partitions.
- The coordinator selected four distinct candidates: three with 480 MiB L3
  and one with 260 MiB L3 (1,700 MiB / 1.66 GiB aggregate reported L3).
- All four selected row-shard packets were read and validated.
- The four owned row ranges covered the 16-row input exactly once.
- The four 32-byte halo rows matched their corresponding reassembled boundary
  rows.
- The coordinator reassembled the nonlinear and cross-mix tensors, ran the six
  remaining graph nodes and compared the final 32×16 tensor against a complete
  serial execution.
- Distributed output checksum: `2188098810294502337`.
- Logical packet payload: 1,024 bytes of owned nonlinear/mixed values plus
  128 bytes of halo data, excluding text encoding, headers and artifact
  packaging.
- Scalar and AVX2-hybrid complete-graph paths also produced the exact same
  checksum.

The coordinator reported `MF_DRP_DISTRIBUTED_GRAPH=PASS`,
`halo_checks=PASS`, `row_coverage=EXACT` and
`scalar_reference=EXACT`.

**Concurrency qualification:** the selected four graph-shard time intervals
did not overlap in this run. The same is true of the selected long-running
matrix shard intervals. Therefore, this run proves that distinct hosted
machines computed distinct graph partitions and that the coordinator
reconstructed them exactly, but it does not yet prove simultaneous four-host
graph execution or a parallel speedup. The follow-up hosted run [#52058060239](https://github.com/pirateal/MatrixFlow/actions/runs/52058060239) completed successfully. It measured **11.346 seconds** of overlap for the four 30-second matrix-tile workers, and the row-sharded graph again reconstructed exactly. Its four graph-shard intervals still did not overlap, so simultaneous graph-prefix execution remains a separate, unproven property.

A new bounded graph-shard execution run is being triggered by this update. Each graph worker now repeats the nonlinear FP4 plus 2D cross-mix calculation for 30 seconds, changes its row traversal order on every pass, and folds every pass output into a volatile checksum. The coordinator also requires more than one compute pass per selected graph shard. This is intended to make the graph concurrency measurement reflect repeated operator execution, not a short packet-generation interval.

The worker graph currently computes the nonlinear and cross-mix prefix.
Transpose and the six dependent suffix nodes run at the coordinator after
reassembly. Input values are regenerated from the graph seed on each worker;
they are not yet broadcast from an external tensor source. Artifact
store-and-forward is still the transport, not a direct peer fabric.


## Bounded concurrent graph-shard execution mode

The row-shard command now accepts an optional bounded compute duration:

`mf_drp_graph shard GRAPH SHARD_INDEX SHARD_COUNT OUTPUT [duration_ms]`

When a duration is supplied, the worker recomputes its actual nonlinear FP4
and cross-mix partition until the deadline, then writes the last exact packet.
The workflow starts all four alternative row-shard processes concurrently on
each candidate host, with a 30-second bound. The coordinator still selects
four distinct cache-ranked candidates and measures the chosen shard intervals
in nanoseconds.

This is deliberately bounded rather than an endurance run. The first workflow revision [#52058337732](https://github.com/pirateal/MatrixFlow/actions/runs/52058337732) was cancelled while overlapping candidate runs were being reconciled. The hardened revision is now [#52058464453](https://github.com/pirateal/MatrixFlow/actions/runs/52058464453); it is queued behind an older runner job. Hosted validation is pending. The prior graph proof remains valid, but the
simultaneous-four-host claim remains unproven until the selected intervals
overlap in the new run.


## Timing-corrected distributed graph run — PASS

Run [#52058060239](https://github.com/pirateal/MatrixFlow/actions/runs/52058060239)
completed successfully with nanosecond graph-shard timestamps.

- Six candidates met the 256 MiB L3 qualification threshold.
- The selected four candidates reported 480 MiB + 260 MiB + 260 MiB + 260 MiB
  = 1,260 MiB aggregate L3 across separate cache domains.
- Distributed graph packet validation, halo comparison, exact row coverage,
  six-node coordinator suffix and final scalar comparison all passed.
- Scalar and AVX2-hybrid graph checksums both equalled
  `2188098810294502337`.

The selected graph shard intervals still did not overlap. The new bounded-repeat
implementation is intended to measure actual concurrent shard computation
rather than the few milliseconds needed for a single tiny row tile. Its hardened validation is queued as
[#52058464453](https://github.com/pirateal/MatrixFlow/actions/runs/52058464453).


## Repeated row-shard execution hardening

The timed row-shard loop now uses pass-dependent row traversal and a volatile per-pass checksum sink. This prevents an \`-O3\` build from treating repeated deterministic passes as unobservable work. The resulting packet still contains the same deterministic rows, so the coordinator's halo, checksum and full serial-output checks remain unchanged.

The workflow now rejects a selected graph shard if it reports fewer than two compute passes. Each candidate starts all four 30-second graph-shard workers concurrently and records nanosecond start/finish boundaries. The new hosted run must pass its simultaneous-interval calculation and the existing packet/halo/reference checks before simultaneous graph execution is claimed.


## Latest runner scheduling state

The current timed-repetition revision is commit
`1a9d55124925cfe0a4f53df72f982313ce0b763e`. Its Actions run is
[#52058464453](https://github.com/pirateal/MatrixFlow/actions/runs/52058464453).
At report update time the run is pending with no candidate jobs started; an
older run has one job still reported in progress after the other candidate
jobs were cancelled. This is a hosted-runner scheduling blockage, not a new
numerical failure. No simultaneous-execution result is claimed until the
queued run actually completes.


## Current active validation — 27 December 2026

To clear the stale concurrency lock left by the earlier cancelled run, the
workflow was moved to a fresh concurrency group. The corrected workflow commit
is `b0e044a7522839af9989285037e36b8b7bead40e`.

The new Actions run is
[#52058613202](https://github.com/pirateal/MatrixFlow/actions/runs/52058613202).
At the time this report update was committed, ten of twelve candidate jobs
were active and two were queued. The active jobs had passed cache interrogation
and were progressing through the concurrent matrix and/or graph-shard stages.
The coordinator had not begun. No result from the 30-second repeated graph
execution test is claimed yet.

The previous validated result remains run #52058060239 for scalar/AVX2 equality
and distributed graph packet reconstruction, with the limitation that the
selected graph intervals did not overlap. The active run is intended to close
that concurrency gap.


## Repeated-work cohort measurements — candidate artifacts received

All 12 candidate jobs in run
[#52058613202](https://github.com/pirateal/MatrixFlow/actions/runs/52058613202)
have completed successfully and uploaded their artifacts.

Every candidate ran all four alternative 2D graph row partitions concurrently
for the configured 30,000 ms window. The shard output records
`duration_ms=30000` and between approximately 18.8 million and 33.6 million
complete partition passes per shard, depending on the runner. All shard
commands returned `RESULT=PASS`.

From the complete candidate artifacts, the four highest-L3 candidates are:
- Candidate 7: 480 MiB L3.
- Candidate 9: 480 MiB L3.
- Candidate 2: 260 MiB L3.
- Candidate 11: 48 MiB L3.

Aggregate reported L3 is 1,268 MiB (about 1.24 GiB) across four independent
cache domains. Three of the four candidates meet the individual 256 MiB
threshold; the fourth is selected because it is the next-highest successful
candidate and the aggregate capacity remains above 1 GiB.

Using the four selected candidate jobs' nanosecond start/end records, their
execution intervals have approximately 14.2 seconds of common overlap. This
is computed from candidate artifact timestamps and is a provisional
measurement; the coordinator job is still queued and has not yet emitted its
own selection/overlap result or run the final distributed packet verifier.

Pending coordinator result: run
[#52058613202](https://github.com/pirateal/MatrixFlow/actions/runs/52058613202).
The complete distributed-graph claim requires the coordinator to confirm
`MF_DRP_GRAPH_SIMULTANEOUS_SHARDS=PASS` and
`MF_DRP_DISTRIBUTED_GRAPH=PASS` with the expected checksum
`2188098810294502337`.


## Four-host simultaneous graph execution — PASS

Run [#52058613202](https://github.com/pirateal/MatrixFlow/actions/runs/52058613202) completed successfully on commit
`b0e044a7522839af9989285037e36b8b7bead40e`.

All 12 candidate jobs passed. Each candidate:
- Interrogated its CPU/cache topology.
- Ran the bounded cache-reuse and four-worker matrix stages.
- Compiled the 2D FP4 graph runtime.
- Launched four row-shard alternatives concurrently.
- Recomputed the actual nonlinear FP4 and cross-mix partition for 30 seconds.
- Uploaded its final row packets and nanosecond execution intervals.

The coordinator selected four distinct candidate hosts:

| Graph shard | Candidate | Reported L3 | Repeated 30-second shard passes |
|---:|---:|---:|---:|
| 0 | 9 | 480 MiB | 27,610,035 |
| 1 | 7 | 480 MiB | 27,317,649 |
| 2 | 2 | 260 MiB | 18,845,273 |
| 3 | 11 | 48 MiB | 19,067,126 |

Aggregate reported L3 was 1,268 MiB (1.238 GiB) across four separate cache
domains. Three candidates met the individual 256 MiB threshold; the fourth
did not. The aggregate exceeded the 1 GiB target.

**Simultaneous execution:** the coordinator computed the intersection of the
four selected shard execution intervals from their nanosecond start/finish
records. It reported
`MF_DRP_GRAPH_SIMULTANEOUS_SHARDS=PASS overlap_ns=14209390572`, or about
14.209 seconds of common overlap across the four distinct hosts.

**Distributed graph reconstruction:** the coordinator reported
`MF_DRP_DISTRIBUTED_GRAPH=PASS` with:
- Four row shards covering all 16 input rows exactly once.
- All four boundary halo rows verified.
- 128 bytes of halo values and 1,152 bytes of logical packet payload
  (excluding text-format expansion, packet headers and artifact packaging).
- Six remaining graph nodes executed after reassembly.
- Final output shape 32×16.
- Exact checksum `2188098810294502337`.
- `halo_checks=PASS`, `row_coverage=EXACT`,
  `scalar_reference=EXACT`.

The same coordinator run also reconfirmed:
- Scalar and AVX2-hybrid graph executions agree exactly at checksum
  `2188098810294502337`, after exhaustive testing of all 65,536 FP4 states.
- Four-worker matrix tile exact verification: 262,144 partial products,
  combined checksum `1408535668497956135`.
- Seven-node typed graph self-test and independent scalar oracle: output
  `-3585`, checksum `14296769516952327481`.

**What this proves:** four distinct hosted x86 machines simultaneously
recomputed different partitions of the same deterministic 2D FP4 lattice
graph; their results were collected, checked and reassembled into the exact
serial graph output.

**What it does not yet prove:** direct peer-to-peer communication, a coherent
or reservable shared cache, distributed execution of the graph suffix, or
end-to-end acceleration over an optimized single-host implementation. The
worker inputs are deterministically regenerated from the graph descriptor,
and partials are transferred through GitHub Actions artifact
store-and-forward. The suffix still executes at the coordinator.
