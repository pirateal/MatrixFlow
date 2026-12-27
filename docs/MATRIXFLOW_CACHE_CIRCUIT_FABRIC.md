# MatrixFlow Cache-Resident Virtual Circuit Fabric

**Status:** all three circuit prototypes pass correctness tests; the full Xeon cohort was user-cancelled after eight distinct exact-target machines qualified. Four completed full ALU and register-pipeline sweeps, while recurrent-feedback sweeps were interrupted. No target jobs remain active. The corrected cache/FP4 harness v2 self-test passed. A new packed-FP4-to-circuit bridge now shares the original 64-lane ALU kernel and passes local exactness tests; its first CI validation is in progress.  
**Branch:** `matrixflow-cache-hunter-v1`  
**Primary implementation:** `experiments/circuit_replication/matrix_circuit_replication.cpp`  
**Benchmark name:** MatrixFlow Integrated Circuit Replication Benchmark (ICRB)

## 1. Objective

The objective is to use MatrixFlow's matrix/lattice representation to instantiate and execute large populations of logical circuit instances while their active state remains close to the CPU execution units, ideally in the host's L3 cache where the measured working set and hardware permit it.

This is not simply a Conway optimisation. Conway remains a useful exact stencil and communication test. The new workload makes the virtual circuit population itself the primary benchmark.

The working hypothesis is:

> Represent the wires and state of many identical logical circuits as dense MatrixFlow planes, then execute one structured Boolean/matrix transformation across many independent circuit instances. Keep the active input, output and intermediate-state working set cache-local for as long as possible.

The relevant performance measures are circuit instances evaluated per second, exactness, bytes per circuit instance, cache-miss behaviour, memory traffic, core scaling and (later) distributed communication overhead.

## 2. What “circuit replication” means here

In this research programme, **virtual circuit replication** means creating many independent logical instances of a circuit template in a software-managed matrix/bit-plane representation. A CPU instruction evaluates the same Boolean transformation across multiple independent lanes.

It does **not** mean that software has fabricated or physically copied transistors, or that it has created a new physical integrated circuit. Physical synthesis, FPGA mapping or silicon fabrication would be separate stages and require a hardware description, synthesis tools and physical design flow.

The useful MatrixFlow proposition is that circuit behaviour, state, connectivity and replication can be represented and scheduled differently from a conventional one-object-at-a-time software simulation.

## 3. Why target L3

The Cache Hunter work verified a historical cohort of 20 simultaneously active runner VMs, each reporting 480 MiB of VM-visible L3: an arithmetic aggregate of 9.375 GiB. This was a temporary cohort across multiple workflow runs. It was not a single coherent cache, does not prove exclusive physical cache ownership and is not a persistent pool. See [CACHE_HUNTER_20_XEON_6975PC_RESULTS_2026-12-27.md](CACHE_HUNTER_20_XEON_6975PC_RESULTS_2026-12-27.md).

Each machine must be treated as an independent cache domain. MatrixFlow must place a circuit tile on the CPU that will execute it, reuse its local state, and move compact deltas or partial results over the network only when necessary. Summing L3 capacity across nodes does not create remotely addressable cache memory.

CPU caches are hardware-managed. Software cannot generally allocate arbitrary addresses directly into L3 or guarantee their permanent residency. The practical controls are:

- Choose an active working set that fits below the measured cache-residency knee.
- Align and tile data to cache-line boundaries.
- Reuse input, intermediate and feedback state before eviction.
- Partition work to avoid false sharing and unnecessary cross-core traffic.
- Measure cache references/misses and dependent-load latency where hardware counters are available.
- Compare working sets below, near and above the reported L3 capacity.
- Use Cache Allocation Technology (CAT) only on hosts that expose and permit it; CAT partitions allocation capacity but does not lock arbitrary lines in cache.

A 480 MiB requested working set is a saturation experiment, not a claim that all 480 MiB remains resident. Code, stack, operating-system activity, associativity, other processes and cache policies consume capacity too.

## 4. Proposed architecture

```text
Circuit catalogue / specification
  ALU | logic | register bank | memory controller | matrix processor | neural unit
                 |
                 v
MatrixFlow circuit template compiler
  truth functions | wire graph | state | dependencies | operation semantics
                 |
                 v
MatrixFlow representation / lowering
  FP4 values | Boolean planes | multidimensional tensor coordinates | tile metadata
                 |
                 v
Circuit population builder
  replicate instance state | assign IDs | initialise inputs | set opcodes
                 |
                 v
Cache-aware local runtime
  tile and align | assign cores | reuse state | execute | validate
                 |
                 v
Hardware Resource Fabric
  node-local cache domains | packed transfers | tile ownership | fault/retry
```

### 4.1 Circuit catalogue

The first target is a configurable 4-bit ALU. Later templates should include a register bank, small matrix memory, decoder, full adder array, reduction unit, and a connected ALU/register pipeline.

Each template must specify exact semantics, input and output widths, state elements, timing/iteration model, and a conventional reference implementation.

### 4.2 MatrixFlow lowering

The initial lowering maps each logical wire to a 64-bit plane. Bit `i` in a plane carries that wire's value for logical circuit instance `i`. One 64-bit Boolean operation therefore evaluates 64 independent circuit instances in parallel. The new ALU → register bank → ALU pipeline uses the same bit-plane model for separate stage opcodes, independent per-lane register selectors and four 4-bit registers per lane.

This is the first demonstrated mapping, not the final MatrixFlow compiler. The next compiler revision should be able to lower multidimensional FP4/lattice structures and explicit circuit connectivity into tiled wire planes and local interaction cores.

### 4.3 Cache-aware placement

Each worker owns a local collection of circuit tiles. A tile contains the inputs, state, outputs and metadata needed by its circuit population. Threads own disjoint ranges of aligned tiles. A persistent worker pool should keep thread creation out of the per-iteration path.

The scheduler must use measured cache topology, cache latency/bandwidth curves, core availability and memory headroom. It should target a safe fraction of measured usable L3, not automatically consume the full advertised capacity.

### 4.4 Distributed placement

Across hosts, each circuit tile has one authoritative owner. Neighbouring or dependent circuit groups exchange explicit, versioned messages. The design is not remote L3 access and not a coherent global cache. The first distributed stage is a four-host test; 20-host scaling comes only after correctness, network overhead and scheduling are measured.

## 5. ICRB v1 native representation

Source: [experiments/circuit_replication/matrix_circuit_replication.cpp](../experiments/circuit_replication/matrix_circuit_replication.cpp). The connected stateful pipeline is implemented separately in [matrix_pipeline_benchmark.cpp](../experiments/circuit_replication/matrix_pipeline_benchmark.cpp).

One aligned `CircuitWord` contains 15 useful 64-bit planes:

- Four A input bit planes.
- Four B input bit planes.
- Two opcode planes.
- Four result planes.
- One carry-out plane.

The structure is aligned to 64 bytes and occupies 128 bytes (two cache lines). It therefore represents 64 independent 4-bit ALU instances at a working-set cost of 2 bytes per logical instance, including inputs, opcode, result and carry. Circuit topology is shared by all 64 lanes; the 128-byte record stores lane data, not 64 copies of the instruction graph.

Operations:

| Opcode | Function | Exact definition |
|---:|---|---|
| 0 | ADD | `(A + B) mod 16`, with carry-out |
| 1 | XOR | `A xor B` |
| 2 | AND | `A and B` |
| 3 | OR | `A or B` |

The bit-sliced kernel computes per-bit propagate/generate planes, ripple carry across the four bit positions, and selects the requested result with opcode masks. A separate lane-by-lane scalar implementation uses the same input planes and emits the same output planes.

## 6. Correctness gates

The native self-test includes:

1. Exhaustive evaluation of all 16 × 16 input pairs for each of four opcodes: 1,024 cases.
2. 65,536 seeded random circuit lanes.
3. Exact comparison of all output nibbles and ADD carry bits against a separate scalar ALU function.
4. Two-stage ALU-to-ALU composition: stage 1 feeds its 4-bit result and the original A input into stage 2; both exhaustive and seeded lane sets are checked against a separate scalar cascade reference.
5. Timed working-set runs verify every circuit instance, not merely a checksum or sample.

The scalar path is both a correctness oracle and a throughput baseline. Its throughput comparison must be described accurately: it iterates one lane at a time and extracts/assembles lane values from the same bit-plane layout. This highlights the bit-sliced representation's batch parallelism, but it is not a comparison against a highly optimised vendor ALU or an independently optimised array-of-structures implementation.

## 6. Stateful ALU → register-bank → ALU pipeline

Source: [experiments/circuit_replication/matrix_pipeline_benchmark.cpp](../experiments/circuit_replication/matrix_pipeline_benchmark.cpp).

The second prototype extends isolated circuit replication into a small connected datapath. Each 64-lane `PipelineWord` is 384 bytes (six 64-byte cache lines) and contains:

- Three 4-bit input buses: A, B and C.
- Independent 2-bit operation selectors for each ALU stage.
- Independent 2-bit destination and source selectors for each lane.
- Four 4-bit registers per lane (256 register bits across 64 lanes).
- Stage-0 result and carry, final result and carry.

Pipeline semantics are intentionally explicit:

1. Stage 0 computes `ALU0(A, B, op0)`.
2. The 4-bit result is written to the selected register `registers[dst]`.
3. The register bank is read using `src` **after** the write. Therefore `dst == src` has same-cycle write-through/read-after-write semantics.
4. Stage 1 computes `ALU1(registers[src], C, op1)`.
5. The test checks both stage results, both carry bits and all four final register values against a lane-by-lane scalar reference.

The self-test deliberately covers all 16 destination/source selector pairs, with each of the four opcode values used at both ALU stages, then validates 65,536 seeded random lanes. This tests circuit connectivity, register-state updates and per-lane selection, not merely repeated copies of an isolated ALU.

**CI evidence:** the complete combined CI run [52125046584](https://github.com/pirateal/MatrixFlow/actions/runs/52125046584) succeeded. It compiled all three native prototypes, passed the stateful pipeline selector/random tests, the recurrent feedback selector and 32-tick tests, and the original ICRB truth-table/random/cascade tests. It completed all three quick performance sweeps and archived six JSON/log files.

The connected ALU → register-bank → ALU pipeline quick-profile results from this run were:

| Working set | Circuit instances | Bit-sliced evaluations/s | Scalar evaluations/s | Ratio |
|---:|---:|---:|---:|---:|
| 1 MiB | 174,720 | 4.163 billion | 26.52 million | 156.97× |
| 4 MiB | 699,008 | 2.899 billion | 29.43 million | 98.51× |
| 16 MiB | 2,796,160 | 2.561 billion | 29.19 million | 87.74× |
| 32 MiB | 5,592,384 | 2.423 billion | 29.41 million | 82.37× |

The standalone ICRB quick profile in the same run measured 12.08, 10.59, 4.15 and 4.00 billion bit-sliced lane evaluations/s at 1, 4, 16 and 32 MiB respectively, against 82.00–83.76 million scalar evaluations/s. The corresponding ratios were 147.35×, 126.44×, 49.66× and 48.21×. Every point reported exact checksum agreement.

These are results from a GitHub-hosted runner, not the Xeon 6975P-C Cache Hunter machines. The runner allocation differed from the earlier run [52124041876](https://github.com/pirateal/MatrixFlow/actions/runs/52124041876), so rates and ratios vary; compare implementations within the same run rather than treating different hosted allocations as a controlled CPU comparison. The requested working-set size does not prove L3 residency. The 384-byte pipeline record is a data-structure footprint for 64 lanes, not a physical gate count or transistor layout. Both benchmarks use seeded resets, alternating scalar/bit-sliced order, median timings and full state/output checks. Quick profiles cover 1/4/16/32 MiB; full profiles cover 16/64/128/256/384/448/480/512 MiB.

### 6.1 Recurrent two-ALU feedback circuit

Source: [experiments/circuit_replication/matrix_feedback_benchmark.cpp](../experiments/circuit_replication/matrix_feedback_benchmark.cpp).

This extends the connected datapath to a recurrent circuit population. Each aligned 384-byte FeedbackWord holds 64 independent circuits, with two 4-bit input buses, two 2-bit ALU opcodes, four independent two-bit register selectors, four 4-bit registers per lane, both stage outputs and carry planes. Its nominal data footprint is six 64-byte cache lines, or 6 bytes per logical circuit lane including inputs, control, state and outputs.

One circuit tick has explicit state-transition semantics:

1. Read the selected source register for ALU 0 from the state at the beginning of the tick.
2. Compute ALU0(R[src0], B, op0) and write the result to R[dst0].
3. Read the selected source for ALU 1 from the updated register bank. Therefore src1 == dst0 observes the stage-0 write in the same tick.
4. Compute ALU1(R[src1], C, op1) and write the result to R[dst1].
5. If dst1 == dst0, stage 1 writes last and wins the same-register write conflict.
6. The resulting four-register state becomes the input state for the next tick.

This creates real inter-tick feedback: stage 1 can write a register that stage 0 reads on the next tick, and stage 1 can read stage 0's current-tick write. The scalar implementation applies this ordered state transition one lane at a time. The bit-sliced implementation applies selector masks, ALUs and register writes to all 64 lanes in parallel.

The self-test covers all 256 combinations of the four source/destination selectors, all 16 opcode pairs and write-collision cases, then 65,536 seeded random circuits over 32 consecutive state ticks. It compares every register plane, both stage outputs and both carry planes against the scalar reference at every tick.

**CI correctness:** run [52125046584](https://github.com/pirateal/MatrixFlow/actions/runs/52125046584) passed all selector/opcode coverage and the 65,536-lane, 32-tick scalar-equivalence test.

**Recurrent quick-profile results from that same GitHub runner:**

| Working set | Circuit instances | Ticks per sample | Bit-sliced circuit-ticks/s | Scalar circuit-ticks/s | Ratio |
|---:|---:|---:|---:|---:|---:|
| 1 MiB | 174,720 | 16 | 1.438 billion | 27.49 million | 52.30× |
| 4 MiB | 699,008 | 16 | 1.609 billion | 28.25 million | 56.95× |
| 16 MiB | 2,796,160 | 16 | 1.513 billion | 28.65 million | 52.83× |
| 32 MiB | 5,592,384 | 16 | 1.348 billion | 26.54 million | 50.79× |

All four recurrent benchmark points reported exact scalar/bit-sliced checksum agreement. A circuit-tick is one complete two-ALU state transition for one circuit instance. This is a software-emulated virtual circuit throughput metric, not a clock frequency, physical gate rate, or proof of cache residency.

## 7. Cache-size benchmark protocol



`--quick` profile:

- 1, 4, 16 and 32 MiB working sets (including the local VM's reported L3 capacity).
- One untimed warm-up pass.
- Two measured passes per sample.
- Three samples; report the median.
- Alternate which implementation runs first to reduce cache-order bias.
- Run both bit-sliced and lane-by-lane scalar versions.

`--full` profile:

- 16, 64, 128, 256, 384, 448, 480 and 512 MiB working sets.
- One untimed warm-up pass.
- Four measured passes per sample.
- Five samples; report the median.
- Run both implementations and verify all outputs.

For each point, report target and actual bytes, number of circuit instances, bit-sliced and scalar median time, evaluations/second, relative speedup, checksum and exactness.

The 480 MiB point brackets the reported 6975P-C guest-visible L3 capacity; 448 MiB is a near-capacity point and 512 MiB is deliberately beyond it. On other CPUs use their actual topology to interpret the sweep.

Important controls for target-host runs:

- Record CPU model, microcode/architecture when available, logical and physical topology, L1/L2/L3 cache sizes and sharing masks.
- Record compiler version and flags.
- Run without competing workloads where possible; repeat on several separately acquired target runners.
- Use `perf stat` or equivalent for cache references, LLC misses, cycles, instructions and context switches when permitted.
- Also run dependent pointer-chase and sequential bandwidth probes; a nominal L3 size alone is not enough.
- Distinguish cold/streaming results from warmed/reused results.
- Do not describe requested allocation size as measured cache occupancy.

## 8. Local smoke-test evidence (not target Xeon evidence)

The source was compiled and run in the current development container with:

- CPU: AMD EPYC 9V74 80-Core Processor.
- VM-visible logical CPUs: 3.
- Reported VM-visible L3: 32 MiB.
- Compiler: `g++ -std=c++20 -O3 -march=native -Wall -Wextra -Wpedantic -pthread`.
- Quick profile: 1, 4, 16 and 32 MiB.

Observed local quick-profile results:

| Working set | Circuit instances | Bit-sliced evaluations/s | Scalar lane evaluations/s | Ratio |
|---:|---:|---:|---:|---:|
| 1 MiB | 524,288 | 12.37 billion | 73.91 million | 167.35× |
| 4 MiB | 2,097,152 | 13.32 billion | 96.70 million | 137.74× |
| 16 MiB | 8,388,608 | 12.75 billion | 96.76 million | 131.72× |
| 32 MiB | 16,777,216 | 12.86 billion | 100.69 million | 127.77× |

All cases reported exact output equality. These results are an initial local proof that bit-sliced lanes can amortise the logical circuit work. They are not measurements on the Xeon 6975P-C target, they do not establish L3 residency, and the ratio is specific to this scalar baseline and container/compiler configuration. Re-run on the target CPUs before drawing hardware conclusions.

## 9. Relationship to existing MatrixFlow work

- [Matrix-chip-list](../Matrix-chip-list) already outlines a Matrix ALU, Matrix Memory/Cache, Matrix GPU/MPU, Neural Network Processor, Matrix Logic Unit and interconnect.
- [Matrix-chip-list-2](../Matrix-chip-list-2) outlines Matrix Virtualization, Matrix Scheduler, Memory Hierarchy, Logic Synthesis, Cluster Management and resource allocation.
- [MATRIXFLOW_20_XEON_CACHE_COMPUTE_TEST_PLAN.md](MATRIXFLOW_20_XEON_CACHE_COMPUTE_TEST_PLAN.md) defines each host as a cache-local compute island and specifies FP4/tile and distributed tests.
- [cache_fp4_bench.cpp](../experiments/xeon6975pc_bench/cache_fp4_bench.cpp) tests FP4 packing, Z16/GF(2) operations, cache working-set curves and tiled integer GEMM.
- [MATRIXFLOW_CONWAY_20_CPU_CELLULAR_AUTOMATA_PLAN.md](MATRIXFLOW_CONWAY_20_CPU_CELLULAR_AUTOMATA_PLAN.md) remains the deterministic stencil/halo correctness workload.

ICRB is complementary: it measures the population and execution of logical circuits, rather than only generic FP4 throughput or stencil updates.

## 10. Roadmap and acceptance gates

### Gate A — bit-sliced ALU population (implemented)

- Exhaustive and random exactness tests pass.
- Quick and full profiles compile.
- CI runs the quick profile and archives the JSON report.

### Gate B — actual target L3 behaviour

- Reacquire exact-target Xeon 6975P-C candidates using the existing bounded Cache Hunter method.
- The exact-target workflow runs ICRB, stateful pipeline and recurrent feedback quick/full profiles on accepted hosts. In [run 52125607105](https://github.com/pirateal/MatrixFlow/actions/runs/52125607105), four exact CPU/L3 matches were identified (004, 006, 009, 018); candidate 004 completed ALU and pipeline sweeps but hit the 35-minute job timeout during feedback. Three other target sweeps were active at the latest audit. Candidate 004's raw log includes exact ALU and pipeline results, but no packaged per-host artifact was produced.
- Increase the job timeout or split the full sweeps into separate bounded stages, then rerun the feedback benchmark and collect complete per-host artifacts.
- Correlate throughput knees with cache-miss counters and pointer-chase latency.
- Identify a safe per-node cache working-set target.

### Gate C — connected circuit networks

- **Two-stage ALU-to-ALU cascade is implemented and exact-tested** (the second ALU consumes the first stage's 4-bit output and the original A operand).
- **Stateful ALU → four-register bank → ALU pipeline is implemented and CI-tested**, with independent stage opcodes and per-lane read/write selectors. The GitHub-hosted quick profile measured 4.29–4.44 billion bit-sliced circuit evaluations/s over 1–32 MiB; this is not target Xeon evidence.
- **Two-ALU recurrent feedback prototype is implemented and exact-tested** with ordered state writes, same-tick read-after-write/write-conflict semantics, and 65,536 randomized circuits across 32 consecutive ticks; the standalone correctness tests passed on GitHub-hosted and exact-target Xeon jobs. Its target-host full performance sweep remains outstanding because candidate 004 reached the 35-minute workflow timeout.
- Run full cache sweeps on the 6975P-C cohort, then extend to larger register banks and additional pipeline stages.
- Test deterministic dependency order and state update semantics.
- Compare full output state against a scalar circuit interpreter.
- Measure instances/second, state bytes/instance and dependency/branch cost.

### Gate D — richer MatrixFlow circuit templates

- Lower GF(2), Z16 and FP4 matrix primitives to the same circuit graph.
- Support tile-local nonlinear transforms and feedback state.
- Extend from 1D wire planes to 2D/4D/6D lattice coordinates.
- Preserve exact reconstruction and explicit numerical tolerances where approximation is introduced.

### Gate E — distributed circuit fabric

- Place circuit populations on four independent hosts.
- Exchange only required boundary/dependency state with version and integrity checks.
- Measure local compute, transfer, synchronisation, scheduling and total time separately.
- Scale to 8, then 20 cache domains only after Gate E's four-host acceptance tests pass.

### Gate F — hardware mapping

Only after the software semantics and compiler representation stabilise should we explore FPGA or ASIC flows. That work would need synthesizable HDL or generated netlists, timing constraints, area/power reports and physical-design validation. ICRB alone does not establish transistor-level circuit replication.

## 11. Reproduction

```bash
g++ -std=c++20 -O3 -march=native -Wall -Wextra -Wpedantic -pthread \
  experiments/circuit_replication/matrix_circuit_replication.cpp \
  -o matrix_circuit_replication

./matrix_circuit_replication --self-test
./matrix_circuit_replication --quick --output icrb-quick.json
./matrix_circuit_replication --full --output icrb-full.json
```

GitHub Actions workflow: [MatrixFlow Circuit Replication CI](../.github/workflows/matrixflow-circuit-replication.yml).

## 9. Initial exact-target Xeon evidence — run 52125607105 (partial)

Candidate 004 qualified as an **Intel Xeon 6975P-C** with four guest-visible CPUs and exactly **480 MiB of VM-visible L3**. Its three circuit self-tests passed on that host:

- Isolated ALU: exhaustive 1,024-case truth table, 65,536 random lanes and cascade checks.
- Stateful ALU/register pipeline: selector coverage and 65,536 random lanes.
- Recurrent feedback: all 256 selector combinations, all opcode pairs and 65,536 random circuits over 32 ticks.

The job then ran full working-set sweeps. The isolated ALU and stateful pipeline completed all requested 16–512 MiB points and emitted exact scalar/bit-sliced checksum results in the job log. At the 480 MiB point:

| Circuit | Bit-sliced evaluations/s | Scalar-reference evaluations/s | Ratio |
|---|---:|---:|---:|
| Isolated 4-bit ALU population | 8.796 billion | 100.72 million | 87.33× |
| ALU/register-bank/ALU pipeline | 1.659 billion | 11.81 million | 140.52× |

These are **software-emulation throughput comparisons against the deliberately simple lane-by-lane scalar reference**, not equivalent physical gate throughput and not proof that the whole working set remained resident in L3. The pipeline source compares final state checksums, and the timed output records exact=true.

**Incomplete-run cause:** candidate 004 started at 14:53:06 UTC and ended at 15:28:21 UTC, at the workflow's configured 35-minute job limit. The feedback full sweep was interrupted; report packaging and the combined circuit artifact were skipped. The ALU and pipeline figures above are retained in the GitHub job log, but candidate 004 has no complete circuit-host report and must remain marked partial.

The same cohort has three additional qualified, distinct runner instances:

| Candidate | Runner ID | Latest state |
|---|---|---|
| 006 | 1000018302 | Full circuit sweep in progress |
| 009 | 1000018254 | Full circuit sweep in progress |
| 018 | 1000018278 | Full circuit sweep in progress |

Candidate 004 used runner ID 1000018253. These are four distinct runner IDs with exact CPU/cache qualification artifacts; only three were still active at the latest check. Do not count this as 20 simultaneously active machines.

The corrected cache/FP4 harness self-test [52126342531](https://github.com/pirateal/MatrixFlow/actions/runs/52126342531) **completed successfully**. It validated schema v2, observable checksums, realistic bandwidth bounds, zero FP4 round-trip mismatches and exact 64/128/256 tiled GEMM reference checks. This validates the harness and reference checks, not a full v2 cache/FP4 performance sweep on all target hosts.

**Next correction:** extend the exact-target job timeout beyond 35 minutes before launching the next cohort. Do not start a second 20-worker search while this 256-candidate run still occupies runners.

## 10. Packed FP4 circuit bridge — first integration step

The new [packed FP4 to circuit bridge](MATRIXFLOW_FP4_CIRCUIT_BRIDGE.md) is the first direct interface from packed MatrixFlow FP4-like nodes into the 64-lane circuit representation. The original ICRB and the bridge now share `matrixflow_bitplane_alu.hpp`; the duplicate ALU kernel was removed from the original ICRB source. The bridge verifies pack/unpack, all 256 input pairs for Z16 and GF(2), 65,539 seeded nodes through 64-lane planes and exact packed reconstruction. Its local quick path is slower than the scalar packed reference because conversion overhead dominates. The next performance experiment is to retain plane-form tiles across several consecutive MatrixFlow operations, rather than unpacking/repacking around every operator.


## 11. Cohort cancellation and quick-test policy

The full acquisition run 52125607105 was cancelled by the user because the 256-candidate full-sweep test was taking too long. GitHub confirmed all 256 jobs terminal (36 success, 220 cancelled, no queued or active jobs). Eight distinct exact-target Xeon 6975P-C / 480 MiB L3 candidate reports were captured; all eight passed compilation and the three circuit correctness tests. Four completed the full ALU and pipeline sweeps, but the recurrent-feedback sweeps and final combined packaging did not complete. Keep those as partial per-host log evidence, not full validated reports.

To prevent a repeat, the Xeon acquisition workflow is now manual-only, limited to candidates 000 and 001, with at most two concurrent jobs and quick mode selected by default. Ordinary pushes no longer launch the acquisition cohort. The circuit validation workflow also defaults to quick mode; a full local sweep requires explicit selection.
