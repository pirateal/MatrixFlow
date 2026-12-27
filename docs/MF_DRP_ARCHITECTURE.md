# MatrixFlow Distributed Reconfigurable Processor (MF-DRP)

## Purpose

MF-DRP is a software-defined compute fabric mapping programmable MatrixFlow structures onto independent x86 workers. It is FPGA-inspired, but does not reconfigure physical silicon: it configures dataflow graphs, packed representations, CPU kernels, cache-aware working sets and explicit message routes.

The first execution target is x86-64 with portable scalar and AVX2 backends.

## Architecture

1. **Logic cells:** deterministic operators over FP4/INT4 values, bit planes or wider accumulators.
2. **Tiles:** groups of cells with defined ports, state and local scratch.
3. **Execution kernels:** scalar or SIMD implementations selected from detected CPU capabilities.
4. **Worker-local memory domains:** each worker owns its registers, L1/L2/L3 caches and DRAM.
5. **Fabric links:** explicit messages carrying packed tiles, partial results, state updates and checksums.
6. **Scheduler:** places tiles according to CPU features, cache topology, working-set size, locality and communication cost.

Aggregate L3 capacity is not one shared cache. A four-worker pool has four independent cache domains. Cache size is a placement hint, not memory that user-space software can reserve; associativity, other processes and runtime activity affect residency.

## FPGA analogy

| FPGA resource | MF-DRP analogue |
|---|---|
| Logic element / LUT | Configurable MatrixFlow operator or truth table |
| DSP slice | AVX2 integer multiply/accumulate kernel |
| Block RAM | Worker-local cache-resident tile/scratch |
| Routing fabric | Explicit message graph and transport |
| Bitstream | MatrixFlow device graph plus compiled kernel bundle |
| Clock domain | Worker execution phase and synchronization boundary |

This is an architectural analogy. CPU instructions still execute on conventional x86 cores, and software routing has serialization and transport costs.

## Proposed device description

```text
device MF4:
  workers: 4
  value_format: signed_int4
  accumulator: int32
  backend: [scalar, avx2]
  topology: cache_local

graph:
  input -> pack_i4 -> nonlinear_cell_grid
        -> local_accumulate -> exchange_partials
        -> deterministic_reduce -> output

checks:
  compare_with_scalar_reference: true
  verify_roundtrip: true
  verify_worker_checksums: true
```

This is a proposed description, not yet a supported compiler syntax.

## Execution contract

- Every operator has a precise arithmetic definition, including signedness and overflow.
- Accumulator width is declared separately from input precision.
- Each tile has deterministic ownership during an execution phase.
- Messages carry graph/tile IDs, sequence numbers, payload length and checksum.
- Missing, duplicate or out-of-order results are rejected.
- Scalar execution is the correctness oracle; SIMD and distributed implementations must match it.
- Benchmarks include packing, staging, communication, reduction and reconstruction costs.

## Cache-aware scheduling

Discover cache levels, sizes, sharing masks and ISA support on every worker. Choose tile working sets below reported last-level cache capacity with headroom. Measure cache misses and DRAM traffic instead of assuming residency.

The scheduler should minimize cache misses, repeated DRAM reads, cross-worker bytes, synchronization barriers and format conversion.

## Milestones

1. Exhaustively test logic-cell truth tables and reversible transforms.
2. Match scalar and AVX2 tile-kernel outputs exactly.
3. Sweep tile working sets and record throughput, cache misses and DRAM traffic.
4. Run a partitioned matrix/tensor operation across four workers and compare with a serial reference.
5. Include transport and staging overhead in end-to-end comparisons.
6. Map a small neural workload only after generic graph execution is validated.

## Existing evidence and open questions

The repository contains an AVX2 packed-INT4 dot-product prototype and AVX2 communication primitives. Existing tests establish correctness for their tested inputs, but do not demonstrate acceleration of a full neural workload.

The randomized GitHub Actions cache hunt measures per-runner candidates. A simultaneous cohort requires four distinct hosts to overlap in time and remain active during the distributed phase. GitHub artifact relay is store-and-forward transport, not direct peer-to-peer networking.

## Demonstration success criteria

- Four distinct active physical hosts with CPU, ISA and cache topology recorded.
- Cache-aware local tile execution on each host.
- Actual coordinator-mediated or peer data exchange.
- Exact combined result against a serial reference.
- Total time and bytes for compute, pack, transfer, staging and reduction.
- Comparison against a single-worker baseline.


## Executable reference implementation (27 December 2026)

The first portable reference tile now lives in `experiments/mf_drp/mf_drp.cpp`.

- A four-symbol nonlinear FP4 transform uses a triangular dependency chain over Z16.
- Its inverse is evaluated in reverse dependency order.
- The self-test checks all 65,536 possible four-nibble inputs and confirms a one-to-one output mapping.
- A deterministic 512×512 signed-INT4 matrix/vector tile uses transformed FP4 inputs and 64-bit accumulation.
- Four workers each compute one quarter of the input reduction axis.
- The coordinator validates shard headers and checksums, reduces the partials, and compares every output against a serial scalar reference.

The cache-fabric workflow now lets every candidate runner calculate all four possible shards. The coordinator ranks successful runners by measured L3 size, selects four distinct candidate jobs, assigns one unique shard to each and verifies the combined result. This decouples worker selection from the candidate-ID-to-shard mapping.

The distributed 512×512 FP4/INT4 matrix tile remains a portable scalar correctness reference; the matrix tile itself is not yet AVX2-accelerated. Its hosted multi-worker execution and exact reduction have passed. A separate 2D lattice graph has a hybrid AVX2 path for four elementwise operators, but has no measured speedup. The project still has no direct peer transport or coherent shared cache.


## Configurable graph runtime v1

An executable graph description is now defined by \`MFGRAPH 1\` files. It declares 2D FP4 tensors and operator nodes with named dependencies. A scalar scheduler builds a topological execution order even when consumer nodes appear before producer nodes in the file.

Initial operators:
- Reversible four-nibble \`fp4_forward\` / \`fp4_inverse\`.
- Nonlinear wrapped-neighbour \`cross_mix2d\`.
- \`transpose2d\`.
- Nibble \`xor_const\`, \`add_const\`, \`mul_const\`.
- Shape-checked elementwise \`xor\` and \`add\`.

The checked-in demo composes a 16×32 tensor through nonlinear FP4 mapping, 2D neighbour mixing, transpose, a second branch and recombination. Its full 512-element result is compared against an independent scalar reference. Local C++17 compilation and self-test pass.

This is the graph interpreter/scheduler milestone, not a native-code graph compiler. The typed arithmetic graph remains a single-process scalar reference. A separate 2D lattice graph runtime has an AVX2-hybrid build for four elementwise nibble operators. Unified graph IR, worker placement, cost-based tiling, distributed graph messages and 3D/4D shape metadata remain future steps.


## Executable graph descriptor v1

The first graph front-end and portable scalar runtime are implemented in
`experiments/mf_drp_graph/mf_graph.cpp`. The runnable example is
`experiments/mf_drp_graph/examples/fp4_fanout_reduce.mfg`.

The line-oriented descriptor supports:

- `input ID GROUPS SEED`: deterministic groups of four packed FP4 values.
- `nonlinear4 ID INPUT`: the reversible four-nibble nonlinear cell.
- `unpack_i4 ID INPUT`: convert each packed word to four signed INT4 lanes.
- `mul_i4 ID INPUT COEFFICIENT`: multiply a signed INT4 vector by an INT4 scalar.
- `add_i32 ID LEFT RIGHT`: elementwise join of two INT32 branches.
- `reduce_i64 ID INPUT`: checked 64-bit reduction.
- `output ID`: select the graph result.

The parser performs single-pass topological and type checking. It rejects
unknown/forward references, duplicate identifiers, invalid operand types and
out-of-range INT4 coefficients. The runtime executes a scalar plan and emits a
deterministic checksum. The test graph exercises fan-out into two coefficient
branches, a join, and a reduction; its result is compared with an independently
written scalar oracle, and a malformed forward-reference graph must be rejected.

This is an executable graph front-end/interpreter, not yet a machine-code
compiler. AVX2 operator kernels, backend selection, graph scheduling across
workers, and direct message transport remain future steps. Its purpose is to
establish graph semantics and an exact reference result before optimizing or
distributing nodes.


### Hybrid AVX2 backend

The graph runtime now has AVX2 vector paths for nibble-wise \`xor_const\`, \`add_const\`, elementwise \`xor\`, and elementwise \`add\`. Inputs and results are masked to four bits. The FP4 nonlinear cell, 2D cross-neighbour mix and transpose remain scalar. CI compares the scalar and AVX2 graph result checksums exactly when the host advertises AVX2.

This is a correctness milestone, not a speedup claim. The current graph tensors store one nibble per byte, and the AVX2 executable is separately compiled for AVX2. Packed-nibble storage and runtime CPU dispatch remain outstanding.


## Current graph implementation

The primary tensor graph example is
`experiments/mf_drp/graphs/demo.mfg`, executed by
`experiments/mf_drp/mf_drp_graph.cpp`. It declares a 16×32 FP4 input and
contains eight operations with deliberately scrambled dependencies. The
scheduler orders the nonlinear FP4 transform, cross-neighbour mixing,
transposes, elementwise operations and joins into a valid dataflow schedule.

The optional AVX2 build accelerates nibble-wise XOR/add operations with
256-bit vectors while preserving the scalar path as the correctness oracle.
The nonlinear transform and 2D routing stages remain scalar. The tensor is
currently represented as one byte per nibble; packed two-nibble storage,
runtime ISA dispatch and measured speedup remain open work.

The graph is presently executed locally by the coordinator. The separate
four-runner matrix tile still uses artifact relay. Mapping graph tiles onto
worker processes and replacing artifact staging with direct transport are
the next integration milestones.


### Separate graph descriptor grammars

The typed arithmetic prototype uses \`MFGRAPH 1\`; the 2D tensor-lattice prototype uses \`MFLATTICE 1\`. They are intentionally distinct formats because their node types and tensor semantics differ. A future integration should normalize both to a shared typed IR rather than mixing the parser grammars.


### Concurrent tile execution

The distributed worker has an optional duration parameter. During a bounded execution window it repeatedly computes its actual FP4-input / INT4 coefficient tile, preserving the final exact partial result for the coordinator. The workflow launches four shard processes concurrently per candidate host and records start/end timestamps. The coordinator selects four distinct hosts and checks whether the four selected shard intervals overlap before reporting a simultaneous-shard pass.

This is intentionally redundant candidate execution: ephemeral GitHub Actions runners cannot be retained and re-assigned after cache discovery. It is a concurrency proof using artifact-relayed output, not live inter-worker messaging. The duration is bounded to 30 seconds.


## Distributed graph row tiles

The first distributed graph split targets the dependency prefix
`input → fp4_forward → cross_mix2d`. Rows are assigned as contiguous ranges.
Because the cross-mix operator reads the following row, each tile carries the
one-row transformed halo at the end of its range; the final partition wraps to
row zero to preserve the graph's toroidal boundary rule.

Each packet contains graph-input identity, shard index/count, global shape,
owned row range, halo row, payload lengths and checksums for nonlinear,
cross-mix and halo data. The coordinator rejects missing or duplicate rows,
invalid dimensions, checksum errors and mismatched halos. It reassembles the
two tensors, runs the graph suffix, and compares the final output exactly
against the serial interpreter.

The current hosted workflow has each candidate calculate all four possible
row partitions, then selects four distinct cache-ranked candidates for the
four logical shards. This is a practical workaround for ephemeral hosted
runners, not an efficient final scheduler. Input values are currently
deterministically regenerated from the descriptor seed on each worker.
GitHub Actions artifacts provide store-and-forward transfer to the coordinator;
there is not yet peer-to-peer halo exchange or a live worker fabric.

The current 16×32 graph demo moves 1,024 bytes of owned tensor values and 128
bytes of halo values across the logical result packets, excluding headers and
artifact packaging. Larger graph shapes, externally supplied tensor transport,
live message links, and distributed execution of the graph suffix remain
future work.


## Validated build status — 27 December 2026

The four-host tile experiment now has a completed simultaneous-execution proof in [Actions run #52057593935](https://github.com/pirateal/MatrixFlow/actions/runs/52057593935).

The coordinator selected four distinct runners:
- Candidate 9: Intel Xeon 6975P-C, 480 MiB reported L3.
- Candidate 7: Intel Xeon Platinum 8573C, 260 MiB reported L3.
- Candidate 4: Intel Xeon Platinum 8573C, 260 MiB reported L3.
- Candidate 2: Intel Xeon Platinum 8573C, 260 MiB reported L3.

These capacities total 1,260 MiB (1.2305 GiB), across four independent L3 cache domains. Each worker ran the actual MatrixFlow FP4/INT4 tile for approximately 30 seconds. The coordinator verified 2.155884663 seconds of overlap among the four selected shard intervals, then reconstructed all 512 output rows exactly from 262,144 partial products. Combined checksum: \`1408535668497956135\`.

The 2D lattice graph scalar and AVX2-hybrid builds also passed hosted exact-output verification in [run #52057234267](https://github.com/pirateal/MatrixFlow/actions/runs/52057234267), with checksum \`2188098810294502337\`. The AVX2 path vectorizes four elementwise operations; no speedup is claimed.

A separate row-sharded graph path distributes the \`fp4_forward -> cross_mix2d\` prefix with a one-row halo. It passed hosted validation in [run #52057760515](https://github.com/pirateal/MatrixFlow/actions/runs/52057760515): packet checksums, exact row coverage, halo equality and the serial 32×16 output all passed. The graph-shard intervals did not overlap in that run, so concurrent graph execution is not claimed.

The matrix-tile test uses redundant speculative execution on ephemeral Actions runners and store-and-forward artifacts. It validates simultaneous computation, not a live peer-to-peer network. Aggregate cache capacity remains several local cache domains, not one shared cache.


### First validated multi-host graph prefix

The row-sharded 2D graph workflow completed successfully in
[Actions run #52057760515](https://github.com/pirateal/MatrixFlow/actions/runs/52057760515).
Four distinct candidate hosts supplied the four row ranges. The coordinator
checked all packet checksums, complete row coverage and the one-row halo
values, then ran the remaining six graph nodes and matched the 32×16 serial
result exactly (checksum `2188098810294502337`).

The selected hosts had reported L3 capacities of 480, 480, 480 and 260 MiB.
Those are independent cache domains, not one shared cache. The selected graph
shard intervals did not overlap in this run, so no simultaneous execution or
speedup is claimed. The graph prefix is distributed, but its transpose and
suffix still execute at the coordinator. Input is deterministically
regenerated on each host and results return through GitHub artifact relay.


### Repeated four-host matrix-tile overlap

A later hosted repetition [run #52057635865](https://github.com/pirateal/MatrixFlow/actions/runs/52057635865) selected three 480 MiB-L3 runners and one 260 MiB-L3 runner, and measured 22.327 seconds of overlap between the four selected 30-second matrix-shard processes. The distributed 512-row output still matched the serial reference. This confirms that the earlier two-second overlap was not the only successful four-host concurrent tile run.


### Timed graph-shard execution

The graph shard worker now accepts a bounded duration of up to 60 seconds. In the hosted concurrency test, four row shards are launched as separate processes concurrently on each candidate. Every 30-second pass changes row traversal order and contributes its output to a volatile checksum sink, while writing the same deterministic final shard packet. The coordinator requires multiple passes and calculates the intersection of the four selected hosts' nanosecond start/end intervals.

This refinement addresses the distinction between a process being alive and the graph operators actually being executed repeatedly. Its hosted run must pass before simultaneous distributed graph execution is claimed.


### Four-host simultaneous graph validation

Run [#52058613202](https://github.com/pirateal/MatrixFlow/actions/runs/52058613202) passed the bounded concurrent graph
experiment. Four distinct selected hosts computed graph shards with a
measured common execution overlap of 14.209 seconds. Their reported L3
capacities were 480, 480, 260 and 48 MiB (1,268 MiB aggregate across separate
cache domains). All four selected tasks completed millions of repeated
partition passes within their 30-second execution windows.

The coordinator verified packet checksums, exact row ownership, all four
halo boundaries, and the remaining graph suffix. The assembled 32×16 result
matched the serial reference exactly at checksum
`2188098810294502337`. Scalar and AVX2-hybrid graph checksums matched as
well.

This is now a demonstrated four-host concurrent graph-prefix execution, not
just selection of four cache-rich machines. It still uses artifact relay,
regenerates the graph input from the descriptor seed on each host, and runs
the graph suffix at the coordinator. It is not a coherent pooled cache and
does not yet show end-to-end speedup.


## Measured four-host INT4 scaling — 27 December 2026

The dedicated silicon benchmark stage is documented in
\`docs/MF_DRP_SILICON_BENCHMARKS_2026-12-27.md\`.

Hosted Actions run [#52060282625](https://github.com/pirateal/MatrixFlow/actions/runs/52060282625)
assigned one single-threaded packed-INT4 AVX2 GEMM row partition to each of
four distinct VMs. Each VM first measured its own full 512×512×512 baseline.
The coordinator reassembled all four 128-row outputs and matched every
element against the full scalar reference (checksum
\`2836178762795063457\`).

The coordinator measured 3.021 seconds of common wall-clock overlap. Against
the full-matrix baseline on the VM with the slowest shard, the parallel
compute-only latency was 2.1246 ms versus 6.9498 ms, or 3.27× speedup and
81.8% efficiency across four worker processes.

This is kernel compute scaling, not an end-to-end application speedup. The
workers regenerate deterministic inputs locally and return outputs through
GitHub Actions artifact store-and-forward. Input broadcast, direct peer
transport, multi-threaded single-host comparison and MoE token throughput
remain open experiments.


## Homogeneous high-cache worker cohort — 27 December 2026

The new homogeneous cohort selector in \`experiments/mf_drp_scaling/runner_cohort.py\` and \`.github/workflows/mf-drp-homogeneous-cohort.yml\` has now completed an end-to-end four-host INT4 shard test.

GitHub Actions run [#52062754487](https://github.com/pirateal/MatrixFlow/actions/runs/52062754487) selected four distinct Ubuntu 24.04 VMs with an exact matching Intel Xeon 6975P-C CPU/cache fingerprint:

- Family/model/stepping: 6 / 173 / 1.
- Guest-visible topology per VM: 4 logical CPUs, 2 visible cores.
- Guest-visible L2 per VM: 4 MiB.
- Guest-visible unified L3 per VM: 480 MiB, shared across all four guest logical CPUs.
- Arithmetic sum of guest-visible L3 reports across four VMs: 1.875 GiB. GitHub does not expose physical hypervisor placement, so this is not proof of four non-overlapping physical LLCs, exclusive per-VM cache reservations, or a shared/coherent cache pool.

The scout saw the selected fingerprint three times. The bounded acquisition stage probed 144 fresh VMs and found 18 exact matches. The coordinator selected one matching worker for each 128-row output shard, requiring an actual common execution interval; the four selected windows overlapped for 20.527895 seconds.

The four workers computed a complete 512×512×512 packed-INT4 GEMM in parallel. Every result element matched the full scalar reference, with checksum \`2836178762795063457\`. The slowest selected shard required 1.749305 ms/pass against a matched single-host full-matrix baseline of 6.953343 ms, yielding **3.9749× compute-only speedup** and approximately **99.4% efficiency** relative to the matched single-thread baseline. The coordinator reported 571.655 full-matrix-equivalent computes per second.

This proves that MatrixFlow's current output-row sharding can run on a homogeneous, cache-rich four-VM cohort while retaining exact numerical output. It remains an artifact-relayed prototype: it does not yet distribute the input tensor or weights over direct peer links, and excludes transfer, start-up and reconstruction overhead from the speedup. The per-VM cache measurements are guest-visible descriptions, not exclusive cache reservations.



## Larger homogeneous INT4 worker cohort — 27 December 2026

The v2 distributed GEMM worker now supports dimension-generic row shards and compact binary packets. Hosted Actions run [#52065850636](https://github.com/pirateal/MatrixFlow/actions/runs/52065850636) reacquired the known Intel Xeon 6975P-C CPU/cache fingerprint from 144 fresh Ubuntu 24.04 candidates. Thirty-two matched the full fingerprint (7–9 candidates per shard slot).

Four selected VMs computed a 4096 × 4096 × 4096 packed-INT4 GEMM, or 68,719,476,736 MACs. The coordinator measured 23.830363 seconds of common execution overlap and verified every output element against the full INT64 scalar reference. Exact checksum: 16479496863165681904.

The slowest selected shard took 1,129.806538 ms/pass against a matched full single-host baseline of 4,504.06918 ms, producing **3.9866× compute-only speedup** and **99.6646% four-worker efficiency**. This is consistent with the earlier 512³ homogeneous result and demonstrates scaling beyond the small cache-resident test.

The v2 packet format stores checked INT32 output values only after INT64 computation; the coordinator restores them to INT64 and verifies the full reference. This reduces packet expansion compared with decimal text. The 4096 test still uses deterministic local input generation and GitHub Actions artifact store-and-forward; direct input broadcast, live worker leases, peer communication and transport-inclusive timing remain the next system milestones.

