# MF-DRP Build Report — 27 December 2026

## Objective

Move MatrixFlow from a cache-aware distributed matrix-vector proof of concept toward a programmable, FPGA-inspired x86 execution fabric.

## What has now been added

### 1. Portable FP4 nonlinear logic cell

Source: `experiments/mf_drp/mf_drp.cpp`

The new reference cell accepts four 4-bit symbols and applies a triangular nonlinear transform over Z16. Each output depends on the current and earlier symbols. The inverse reconstructs the original symbols in reverse dependency order.

The `selftest` command:
- Enumerates all 65,536 possible four-nibble inputs.
- Checks exact forward/inverse reconstruction.
- Checks that all 65,536 outputs are unique.

This is a reversible logic-cell correctness test. It does not claim compression, information amplification, or a speedup.

### 2. A programmable tile workload

The reference tile:
- Generates a deterministic 512-element FP4 input vector.
- Applies the nonlinear four-nibble cell to each group of four input values.
- Interprets the transformed nibbles as signed INT4 values.
- Multiplies them by deterministic signed INT4 matrix coefficients.
- Accumulates into 64-bit partial sums.

The scalar implementation is deliberately the correctness oracle for later SIMD implementations.

### 3. Four-worker execution and deterministic reduction

Each worker computes one quarter of the input-column reduction for all 512 output rows. The coordinator:
- Receives four worker result files through GitHub Actions artifacts.
- Checks shard identity, ranges, row ordering and per-shard checksums.
- Reduces the four partial sums.
- Compares every output row with an independently calculated serial reference.

The workflow now asks each candidate runner to calculate all four possible shards. The coordinator can therefore choose four distinct physical runner jobs by measured cache capacity and assign a different shard to each selected runner. This removes the previous accidental coupling between candidate ID modulo four and logical shard ID.

Transport remains GitHub Actions artifact store-and-forward. It is not direct peer-to-peer networking, shared memory, or a coherent pooled cache.

## First integrated-run findings

Run [#52055237735](https://github.com/pirateal/MatrixFlow/actions/runs/52055237735) completed successfully at workflow level.

- All 12 candidate jobs completed.
- Two candidates reported at least 256 MiB of L3: 480 MiB and 260 MiB.
- Both qualifying candidates belonged to the same logical shard group under the old assignment rule.
- The coordinator therefore selected only 1 of 4 high-cache shards.
- The high-cache distributed circuit was correctly reported as waiting, not passed.
- The ordinary per-candidate matrix shard computations passed.

This was a scheduler/assignment limitation, not a numerical mismatch.

## Current workflow update

The workflow now:
1. Compiles the new MF-DRP reference program on every candidate runner.
2. Exhaustively tests the FP4 logic cell.
3. Computes all four shard alternatives on each candidate.
4. Ranks candidates by measured L3 capacity.
5. Selects four distinct successful candidate jobs, preferring the largest-cache machines.
6. Assigns one unique shard to each selected job.
7. Verifies the combined result against the serial reference.

The updated workflow commit is `73089f37121ed939f84bc595f6e73f299a94f4dd`. Its Actions run must complete before the new implementation can be called validated. A separate run from the preceding workflow commit may still be queued; do not confuse it with the corrected run.

## What is proven vs. what remains

**Implemented, pending the new Actions run**
- Reversible nonlinear four-nibble reference cell.
- Exhaustive 65,536-state test.
- Four-shard nonlinear-FP4/INT4 tile workload.
- Per-shard checksums and deterministic coordinator reduction.
- Cache-ranked selection of four distinct runner jobs.

**Not yet proven**
- Successful end-to-end execution of this new code on the hosted runners.
- Four selected workers executing the same logical phase concurrently.
- Direct inter-worker messaging or low-latency transport.
- AVX2 acceleration of the new nonlinear tile.
- End-to-end speedup over a tuned single-worker baseline.
- A shared or reservable 1 GiB cache. The workers have separate cache domains; their capacities can only be aggregated as a scheduling metric.

## Next engineering steps

1. Confirm the new workflow's compile, exhaustive cell test and exact distributed verification.
2. Record the four selected CPUs, cache topology, ISA flags, runner timestamps and working-set sizes.
3. Add an AVX2 backend for the tile while retaining the scalar oracle.
4. Measure compute-only and full workflow costs separately, including packing, artifact staging, transfer and reduction.
5. Replace artifact relay with a direct transport experiment only where runner networking permits it.
6. Add a small graph descriptor so cells and tiles can be connected and scheduled without hard-coding the workload into the worker program.

## Engineering interpretation

The current implementation is a software-defined, reconfigurable dataflow prototype running on ordinary x86 machines. Its FPGA analogy is now executable at the logic-cell and tile levels, but it is not yet a hardware FPGA and does not reconfigure CPU silicon. The next major milestone is a graph compiler/runtime that maps configurable MatrixFlow cells to scalar or AVX2 kernels and routes tile data across worker processes.


## Follow-up data-diversity correction

The first candidate logs exposed a weakness in the deterministic test data: the original input and coefficient formulas repeated with a short period, making the four shard checksums identical. The arithmetic was still internally consistent, but that pattern was too regular for a convincing partition test.

The source was strengthened in commit `380d945efeede693bf5c8faf0a22de9da15886b0`:
- Matrix coefficients and FP4 input symbols now come from a 32-bit integer mixing function.
- The exhaustive self-test also computes four shard signatures and rejects a collision between them.
- This makes the partition test exercise distinct data rather than four repeated periodic blocks.

The corresponding GitHub Actions run is [#52056060351](https://github.com/pirateal/MatrixFlow/actions/runs/52056060351), queued at the time of this report. The earlier run [#52055921501](https://github.com/pirateal/MatrixFlow/actions/runs/52055921501) used the pre-correction data generator and should be treated as a compile/logic-cell smoke test only, not final distributed-tile validation.


## Configurable graph runtime added

A first graph description and scalar execution scheduler has been added in commit pending validation.

Files:
- \`experiments/mf_drp/mf_drp_graph.cpp\`
- \`experiments/mf_drp/graphs/demo.mfg\`
- \`docs/MF_DRP_GRAPH_RUNTIME.md\`

The graph file describes a 16×32 FP4 tensor, a four-nibble nonlinear cell, a two-dimensional cross-neighbour mixing stage, two transpose stages, a modular bias stage and a branch recombination. Nodes are deliberately listed out of dependency order. The scheduler resolves input availability and emits a topological execution order.

Local build and test results:
- C++17 build with \`-Wall -Wextra -Wpedantic\`: PASS with no compiler warnings after correction.
- All 65,536 four-nibble inputs: forward/inverse reconstruction PASS.
- All 65,536 FP4 outputs unique: PASS.
- Eight graph nodes scheduled in dependency order: PASS.
- Output shape: 32×16 (512 FP4 elements).
- Full output comparison against an independent scalar reference: exact PASS.
- Deterministic demo output checksum: \`2188098810294502337\`.

This is the single-process 2D lattice graph runtime. A separately compiled AVX2-hybrid build now vectorizes four nibble-wise operators; the graph is not yet partitioned across workers or connected to learned neural operators. The 2D cross-mix stencil is explicitly not claimed to be reversible.

The coordinator workflow was also corrected to check out the repository before compiling source files. A new Actions run triggered by the graph-runtime commit must validate the graph in the hosted environment. The earlier distributed arithmetic run remains a separate result and must not be confused with this new graph-runtime validation.


## Executable graph-runtime prototype

A first version of the MatrixFlow graph front-end and scalar runtime has been
added:

- Source: `experiments/mf_drp_graph/mf_graph.cpp`
- Example descriptor: `experiments/mf_drp_graph/examples/fp4_fanout_reduce.mfg`
- Test command: `mf_graph graph-selftest`
- Example command: `mf_graph run experiments/mf_drp_graph/examples/fp4_fanout_reduce.mfg graph-result.txt`

The v1 graph format has typed nodes for packed FP4 input, the nonlinear
four-nibble cell, signed-INT4 unpacking, signed-INT4 scalar multiplication,
INT32 branch addition, and checked INT64 reduction. A seven-node graph forks
one INT4 vector into two multiply paths, joins those results, then reduces.
The test compares the result against a separate scalar oracle and checks that
an invalid forward reference is rejected.

Local verification completed before publication:

- Optimized x86 build with `-O3 -march=native`: PASS.
- Graph self-test and independent scalar comparison: PASS.
- Example descriptor execution: PASS.
- AddressSanitizer + UndefinedBehaviorSanitizer build and self-test: PASS.
- Deterministic scalar output: `-3585`; checksum:
  `14296769516952327481`.

The graph runtime is currently a scalar interpreter and type-checking front-end.
It does not yet emit AVX2 machine code, schedule graph nodes across multiple
hosts, or use direct peer-to-peer transport. The updated Actions workflow will
run the graph self-test and example on every candidate and again on the
coordinator. Cache-residency dwell is bounded to 30 seconds rather than four
minutes.


## AVX2 hybrid graph backend

A second backend was added for the graph runtime. Under an AVX2 build, four elementwise operator classes use 256-bit vector operations: \`xor_const\`, \`add_const\`, elementwise \`xor\`, and elementwise \`add\`. The more complex FP4 transform, 2D neighbour-mixing and transpose stages still use the scalar implementation.

Local validation on an AVX2-capable host:
- Portable scalar build: warning-clean C++17 compilation and full graph self-test PASS.
- AVX2 build (\`-mavx2\`): warning-clean C++17 compilation and full graph self-test PASS.
- Both backends: all 65,536 FP4 cases pass permutation and inverse checks.
- Both backends: all 8 graph nodes scheduled and 512 output values match the independent scalar reference exactly.
- Both backends produce checksum \`2188098810294502337\`.

The Actions coordinator now builds and tests the scalar binary, conditionally builds the AVX2 binary when the runner reports AVX2 support, and rejects any checksum difference. No speedup is claimed: this step verifies an AVX2 execution path only. The current representation still stores one FP4 symbol per byte; packed two-nibbles-per-byte storage and a fair end-to-end benchmark are separate tasks.


## 2D FP4 graph and hybrid AVX2 update

The primary configurable graph implementation is now
`experiments/mf_drp/mf_drp_graph.cpp`, with the descriptor
`experiments/mf_drp/graphs/demo.mfg`.

The demo declares a 16×32 FP4 tensor and intentionally lists nodes in a
scrambled order. The runtime resolves dependencies into an execution schedule.
The graph covers the reversible four-symbol FP4 transform, 2D cross-neighbour
mixing, transpose, constant XOR/add, branch addition and final XOR. The result
is a 32×16 tensor (512 nibble elements).

The AVX2 build uses 256-bit operations for four elementwise operation classes:
constant XOR, constant add, elementwise XOR and elementwise add. The nonlinear
cell, cross-neighbour stage and transpose remain scalar. The representation
currently stores one nibble per byte, so this is not yet a packed-INT4 memory
format. No AVX2 speedup is claimed.

A review of the independent reference path found that it omitted the graph's
constant-XOR and add/join stages. Commit
`ef8aeb5088bc11e01f8a2619f1af1e91831ee9c5` corrected the reference to replay
all graph stages. The corrected expected output checksum is
`2188098810294502337`. The next Actions run is the hosted scalar/AVX2
revalidation for that exact revision.

## Cache cohort evidence and coordinator correction

Run [#52055946345](https://github.com/pirateal/MatrixFlow/actions/runs/52055946345)
ranked five successful candidates at 503,316,480 bytes of L3 each (480 MiB).
The scheduler selected four distinct candidate runners, each reporting
503,316,480 bytes: 1,920 MiB (1.875 GiB) aggregate reported L3 across four
separate cache domains.

That run did not complete the distributed numerical verification: the
coordinator had not checked out the repository before trying to compile the
verifier. The current coordinator job now explicitly checks out the source
before building. This was a workflow setup failure, not a failed arithmetic
comparison. A fresh corrected run is required before claiming the complete
four-runner circuit passed.

## Current validation state

- The basic graph front-end was compiled and executed on a hosted runner; its
  seven-node fan-out/join/reduction test and scalar oracle passed.
- The newer 2D graph runtime and AVX2 comparison are included in the updated
  coordinator workflow.
- The latest reference-corrected Actions run is
  [#52057073568](https://github.com/pirateal/MatrixFlow/actions/runs/52057073568);
  it had not completed when this report was updated.
- The four-runner artifact path remains GitHub Actions store-and-forward. It
  does not provide direct TCP/peer transport or a coherent shared cache.


## Graph prototype boundaries

Two complementary graph prototypes are present and deliberately use different descriptor headers:

- \`MFGRAPH 1\` in \`experiments/mf_drp_graph/mf_graph.cpp\` is a typed arithmetic graph: packed FP4 input, nonlinear four-nibble transform, signed-INT4 unpacking and multiplication, INT32 branch join, and checked INT64 reduction.
- \`MFLATTICE 1\` in \`experiments/mf_drp/mf_drp_graph.cpp\` is a 2D nibble-lattice graph: row/column neighbour mixing, transpose, branches and recombination, with scalar and AVX2-hybrid elementwise execution.

These are separate prototypes, not yet one unified compiler/runtime. Their eventual integration should use a common typed tensor/graph IR while retaining the appropriate operator backends.


## Four-way sustained MatrixFlow tile test

A follow-up implementation changes the candidate stage from a short sequential partial calculation to four independent MatrixFlow worker processes launched concurrently on each runner. The worker command accepts an optional bounded duration; each process repeatedly executes its actual FP4-input / signed-INT4 tile reduction and retains the exact final partial vector for coordinator verification.

The new workflow:
- Starts four shard processes concurrently on every candidate host.
- Runs each for 30 seconds, rather than using a separate cache-only sustain loop.
- Records millisecond start and finish timestamps in a sidecar log for each shard.
- Selects the four best distinct physical runner jobs using their reported L3 capacity.
- Checks the four selected intervals and emits \`MF_DRP_SIMULTANEOUS_SHARDS=PASS\` only if all four overlap.
- Still verifies all selected partials against the unchanged serial scalar reference.

This is a stronger concurrency experiment, but it deliberately computes all four shard alternatives on each candidate machine before selection. It is redundant speculative work used because Actions runners are ephemeral; the coordinator cannot send a new shard assignment to a runner after topology discovery. The artifact path remains store-and-forward, not live peer-to-peer communication.

The updated workflow has been committed; its run must pass before claiming four-way simultaneous MatrixFlow shard execution. The older successful run [#52057234267](https://github.com/pirateal/MatrixFlow/actions/runs/52057234267) remains the validated baseline: four distinct 480 MiB-L3 candidate jobs were selected from five cache-qualified hosts, and distributed arithmetic verification passed. In that prior run, selected shard calculations were staggered, which is why this duration-bounded test was added.


## Distributed row-sharded 2D FP4 graph prototype

The 2D lattice runtime now has two additional commands:

`mf_drp_graph shard GRAPH SHARD_INDEX SHARD_COUNT OUTPUT`

Each candidate runner can produce any of four row partitions. The worker computes
the nonlinear FP4 rows and the dependent two-dimensional cross-mix rows for its
owned range. It also emits one transformed halo row, representing the next
row needed at the lower edge of its partition. The source input is regenerated
from the tensor dimensions and seed in the graph descriptor, and its checksum
is included in every packet.

`mf_drp_graph distributed-verify GRAPH SHARD_DIRECTORY SHARD_COUNT`

The coordinator validates packet headers, graph-input checksum, shard identity,
row ranges, payload dimensions and per-packet checksums. It reassembles the
nonlinear and cross-mix tensors, confirms every global row is present exactly
once, and checks each worker's halo against the corresponding row supplied by
the next partition. It then executes the remaining graph nodes and compares the
final tensor exactly with a full serial graph execution.

The workflow now has each candidate produce all four possible graph shards.
After cache ranking, the coordinator chooses four distinct candidate runners,
selects one shard result from each, and assembles the lattice graph. This is
redundant speculative execution because the ephemeral runners cannot be
re-assigned after discovery. It is still artifact store-and-forward, not direct
worker-to-worker communication. The graph input is regenerated from its seed
on each machine rather than broadcast as an external tensor.

For the 16×32 demo graph with four row partitions, the logical output payload is
1,024 bytes (nonlinear plus cross-mix rows) plus 128 bytes of one-row halo
payload, before artifact packaging and metadata. The final expected graph
checksum remains `2188098810294502337`.

The new hosted validation is run
[#52057757008](https://github.com/pirateal/MatrixFlow/actions/runs/52057757008).
It must pass before the distributed graph stage is marked validated. This is
the first experiment that computes part of the actual 2D graph on candidate
workers rather than running that graph only at the coordinator.
