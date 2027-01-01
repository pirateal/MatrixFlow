# MatrixFlow NPU / heterogeneous accelerator research

Status: research and CPU-only interface prototype; no Qualcomm hardware or SDK execution has been performed.
Branch: `matrixflow-npu-heterogeneous-research-v1`

## Research question

Can MatrixFlow's programmable FP4 logic fabric and cache-local CPU execution coexist with fixed-function neural accelerators such as Qualcomm Hexagon, while retaining MatrixFlow's own graph, semantics, and scheduler?

The working hypothesis is yes as a heterogeneous execution system, but not by reconfiguring the NPU into an FPGA. The NPU remains fixed silicon. MatrixFlow can compile or translate selected graph regions into supported accelerator operations, submit them through a vendor runtime, and route unsupported or exact-logic regions to CPU backends.

## Findings from public Qualcomm material

Qualcomm AI Engine Direct (QNN) exposes accelerator-specific APIs and libraries for Qualcomm CPU, GPU and Hexagon NPU. Its architecture includes tools, device, backend, context, graph and operation-package registry. It can be used directly or through higher-level runtimes such as ONNX Runtime and TensorFlow Lite.

Qualcomm documents custom operation packages for HTP. These are meaningful programmability, but they are custom operators inside a fixed accelerator architecture, not user-defined silicon routing or FPGA LUT reconfiguration. The custom operator must obey the SDK's tensor, memory, compiler and target-architecture contracts.

Hexagon's HVX is a SIMD coprocessor with vector registers, compute units and dedicated memory. It is a possible lower-level target for selected MatrixFlow vector primitives, but access to HVX and HTP is SDK-, target- and device-dependent. HVX code is not equivalent to arbitrary HTP tensor-core programming.

Primary references:
- Qualcomm AI Engine Direct SDK: https://www.qualcomm.com/developer/software/qualcomm-ai-engine-direct-sdk
- Qualcomm Hexagon overview: https://www.qualcomm.com/processors/hexagon
- Qualcomm Hexagon SDK: https://www.qualcomm.com/developer/software/list
- Qualcomm QAIRT HTP custom-op tutorial: https://docs.qualcomm.com/nav/home/htp_auto_tutorial_3_la_gvm.html?product=924033590759186372
- Qualcomm QAIRT operation-package generation: https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/op_package_gen_example.html
- ONNX Runtime QNN Execution Provider: https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html
- ExecuTorch Qualcomm custom-op example: https://github.com/pytorch/executorch/tree/main/examples/qualcomm/custom_op

## Relevance to MatrixFlow

MatrixFlow already has a generic LUT2 representation: each four-bit descriptor encodes one two-input Boolean truth table. It composes these into a four-bit ALU and a bit-sliced 64-lane implementation. This is a strong candidate for a backend-neutral graph representation, but the current CPU implementation is not an NPU kernel.

The first mapping classification should be:

| MatrixFlow operation | Initial target | Reason |
|---|---|---|
| LUT2 / arbitrary Boolean gate | CPU | Not a standard neural tensor operator; preserve exact logic |
| FP4 bit-sliced ALU / control | CPU | Small bitwise/control work; avoid quantization and graph-conversion overhead |
| Large dense INT8 GEMM | NPU candidate | Common tensor-accelerator workload if shape/layout/quantization are supported |
| Convolution / supported activation | NPU candidate | Common neural-network operators |
| Reductions / normalization | Conditional | Runtime and SoC support vary |
| Custom MatrixFlow fused op | Experimental NPU custom-op candidate | Requires a working HTP op package and hardware validation |
| Unsupported / exact fallback | CPU | Correctness and portability |

Important: the four-bit LUT2 descriptor used by this project is a Boolean truth-table encoding, not IEEE FP4 floating point. Do not silently reinterpret it as a neural-network FP4 datatype.

## Proposed execution model

1. MatrixFlow owns the canonical graph, operation semantics, data dependencies and distributed scheduling.
2. A capability probe reports backend identity, operation support, precision, shape/layout limits, memory constraints, runtime version and device identity.
3. A planner partitions the graph only where the backend explicitly advertises support.
4. A QNN adapter lowers eligible graph segments to QNN/QAIRT graphs or registered custom operation packages.
5. CPU backends retain FP4 logic, control flow, exact operations and unsupported nodes.
6. HyperCloud treats an NPU as a worker capability, not as a different source of truth. Work is dispatched only after authenticated worker registration and capability negotiation.

Do not move tiny nodes to an NPU merely because a device advertises high TOPS. Graph compilation, quantization, buffer copies, synchronization and launch overhead can dominate. Partitioning should eventually use measured per-operation latency and transfer costs, not peak TOPS.

## Programmability boundaries

| Level | Research conclusion |
|---|---|
| Load different models / graphs | Supported through vendor runtimes |
| Change weights, tensor dimensions and supported graph structure | Supported within device/runtime limits |
| Add custom neural-network operators | Supported on documented QNN/HTP paths, subject to SDK and target constraints |
| Write lower-level Hexagon DSP / HVX code | Supported on compatible targets using Hexagon SDK |
| Arbitrarily rewire HTP tensor hardware | Not exposed as an FPGA-style fabric |
| Replace the physical NPU datapath with MatrixFlow circuits | Not supported by the public programming model |

## CPU-only prototype in this branch

`experiments/npu_backend/npu_backend_contract.py` is a vendor-neutral capability and graph-partitioning contract. It is deliberately executable on ordinary x86 and ARM CPUs without a Qualcomm SDK. It does not emulate NPU performance or claim that a real device is present.

The tests establish:
- unsupported operations remain on CPU;
- standard tensor operations are delegated only when operation, precision and shape constraints match;
- custom MatrixFlow operators remain on CPU unless an explicit backend capability advertises them;
- graph order and node identity are preserved.

This is an interface/planning test, not an accelerator benchmark.

## 64-lane bit-sliced fabric test

The existing `experiments/cache_circuits/fp4_logic_fabric.c` was added to the x86_64 and aarch64 CI qualification. Both passed the 16 LUT2 truth-table checks, exhaustive 1,024-case four-bit ALU check, and MF4-0 tiny instruction-core comparison. The 1,048,576-lane compute-kernel case produced matching scalar/bit-sliced checksums on both architectures.

- x86_64: 186.67 M scalar lane-results/s vs 12.35 B bit-sliced lane-results/s (66.2x compute-kernel ratio).
- aarch64: 307.26 M scalar lane-results/s vs 21.87 B bit-sliced lane-results/s (71.2x compute-kernel ratio).

These are CPU compute-kernel measurements only. Packing, unpacking, allocation, network transfer and accelerator launch are excluded; they are not NPU results or end-to-end speedups. Full measurements and caveats: [64-lane fabric results](../../experiments/npu_backend/64_lane_fabric_results.md). GitHub Actions: [run 53164682084](https://github.com/pirateal/MatrixFlow/actions/runs/53164682084).

## Fused MatrixFlow operation proof (CPU reference stage)

Added `experiments/npu_backend/matrixflow_fp4_fused_alu.c` with a stable, allocation-free C ABI for one fused array operation: four-bit ADD modulo 16, XOR, AND or OR selected per element. It includes a separate implementation whose adder is built from the project's LUT2 truth-table primitive. This gives a concrete kernel boundary that can later be wrapped by a QNN HTP UDO / Op Package.

Validation run: GitHub Actions run [53164536861](https://github.com/pirateal/MatrixFlow/actions/runs/53164536861).
- x86_64: passed; exhaustive 1,024 input/op combinations, 65,536 deterministic random elements, and ABI null/empty cases.
- AArch64: passed the same tests.
- The first randomized run caught a defect in the *test oracle*: its reference arithmetic had not masked random input bytes to four bits. The oracle was corrected; both architectures then passed. The kernel's exhaustive check had already passed before this harness correction.

This is a CPU-compiled semantic/ABI proof only. It is not an HTP build or NPU performance result.

## Experimental sequence

### Stage 1 — Interface and mapping (this branch)
- Document the real Qualcomm software boundary.
- Define portable backend capability descriptors.
- Test conservative CPU/NPU partition decisions on x86 and ARM.
- Preserve exact CPU execution as the reference.

### Stage 2 — SDK feasibility audit
Without hardware, inspect publicly available SDK headers, examples and licensing/access requirements. Establish which target boards and Hexagon generations are supported. Do not download large proprietary SDKs or add SDK credentials to CI.

### Stage 3 — Hardware-backed proof
When a compatible Qualcomm board becomes available:
- identify SoC, HTP architecture, firmware, QAIRT/QNN and Hexagon SDK versions;
- run Qualcomm-provided samples first;
- build one simple custom operation package;
- compare CPU and HTP outputs exactly where semantics allow;
- record warm-up, compile time, transfer time, execution time, power if measurable, and fallback rate.

### Stage 4 — MatrixFlow mapping
Try one substantial INT8 GEMM first, then a fused MatrixFlow-specific operation. Keep LUT2 and exact FP4 control on CPU unless a custom-op proof demonstrates correctness and a worthwhile speedup. Benchmark end-to-end latency, not TOPS claims.

## Acceptance criteria

No claim of NPU acceleration until:
1. a real supported device and runtime are identified;
2. the operation is confirmed to execute on HTP (not silently fall back to CPU);
3. output correctness is checked against the CPU reference;
4. compilation, transfer and execution costs are reported separately;
5. repeatable end-to-end performance beats the appropriate CPU baseline.

## Current conclusion

The technique is worth pursuing. The practical opportunity is not to turn a Qualcomm NPU into a reconfigurable FPGA. It is to let MatrixFlow preserve its own programmable logic model while offloading selected dense tensor workloads—and possibly carefully designed custom operators—to a fixed, specialised accelerator through a supported programming interface.


## Full-path and resident-pipeline measurements (2027-01-02)

Added \`experiments/npu_backend/test_fp4_end_to_end.c\` and \`test_fp4_pipeline.c\`, both run on native x86_64 and aarch64 CI.

The isolated one-operation full path is slower because packing and unpacking dominate. At 1,048,576 lanes, the measured bit-sliced path was 0.182x scalar on x86_64 and 0.224x scalar on aarch64. The initial one-shot comparison includes bit-sliced tile allocation in its timed region while scalar working buffers are preallocated; it is therefore conservative toward bit-slicing.

The resident-layout pipeline is the more relevant result. Both paths allocate working buffers outside timing. The timed scalar path performs N dependent ALU stages; the bit-sliced path packs once, performs N dependent stages while retaining intermediate state in bit planes, and unpacks once. At 1,048,576 lanes:

| Stages | x86_64 | aarch64 |
|---:|---:|---:|
| 1 | 0.183x | 0.228x |
| 2 | 0.347x | 0.406x |
| 4 | 0.674x | 0.805x |
| 8 | 1.326x | 1.559x |
| 16 | 2.583x | 2.896x |
| 32 | 5.024x | 5.135x |

All output comparisons passed. Break-even occurs between four and eight dependent stages in this workload. This supports retaining intermediate data in the packed layout across fused stages; it does not imply a universal speedup for arbitrary workloads.

Full details and measurement boundaries: [full-path and resident-pipeline report](../../experiments/npu_backend/full_path_pipeline_results.md). CI: [run 53165206037](https://github.com/pirateal/MatrixFlow/actions/runs/53165206037).

The next experiment is a mixed-operation graph pipeline with explicit intermediate reuse and three comparable paths (scalar, bit-sliced with per-stage conversion, and bit-sliced resident/fused). Qualcomm HTP remains untested pending suitable hardware and SDK.


## Mixed-operation resident pipeline (2027-01-02)

Added a three-way comparison for different dependent operations and per-stage operands: scalar arrays; bit-sliced with pack/unpack at every stage; and a resident bit-sliced path with one initial pack and one final unpack. The resident path pre-packs per-stage B/op constants outside invocation timing, modelling static graph weights; dynamic operands require including this preparation cost.

The native x86_64 and aarch64 workflow passed for 65,536, 262,144 and 1,048,576 lanes, with 4/8/16/32 mixed stages and exact output equality across all paths. At 1,048,576 lanes:

| Stages | x86_64 resident speedup | aarch64 resident speedup |
|---:|---:|---:|
| 4 | 1.402x | 1.565x |
| 8 | 2.684x | 2.908x |
| 16 | 4.895x | 5.237x |
| 32 | 8.324x | 8.225x |

The conversion-at-every-stage path was only 0.17–0.22x scalar throughput in this workload: repeatedly leaving and re-entering the packed representation dominates. This is a positive result for resident intermediate reuse, subject to the static-operand and CPU-only measurement boundaries.

Detailed methodology and all reported timings: [mixed-operation pipeline results](../../experiments/npu_backend/mixed_pipeline_results.md). GitHub Actions: [run 53165465214](https://github.com/pirateal/MatrixFlow/actions/runs/53165465214).

Next, explicitly measure graph-preparation/prepacking cost and its amortization across repeated invocations, then test graph fan-out and cache working sets.


## Branching graph and preparation amortization (2027-01-02)

Added \`experiments/npu_backend/test_fp4_branching_graph.c\`: a seven-node DAG with fan-out (A→N0/N1, N0→N2/N4, N1→N3/N4) and merges (N2/N3→N5, N4/N5→N6). Every node has per-lane four-bit operation selectors. The test compares scalar, conversion-at-every-node, and resident bit-sliced execution.

The graph's B operands and operation selectors are prepacked once; graph preparation is measured separately. Each invocation packs A, retains all intermediate nodes in bit planes through branch/merge points, and unpacks only the final result. The test validates every intermediate node against scalar, not only the final output.

Native x86_64 and aarch64 qualification passed: [GitHub Actions run 53166190973](https://github.com/pirateal/MatrixFlow/actions/runs/53166190973).

At 1,048,576 lanes:
- x86_64: preparation 112.44 ms; scalar invocation 49.53 ms; resident invocation 21.02 ms (2.36x); conversion at every node 265.93 ms. Including one-time preparation, four invocations are approximately break-even (1.008x), eight invocations reach 1.41x, and 64 reach 2.17x.
- aarch64: preparation 49.79 ms; scalar invocation 25.07 ms; resident invocation 9.79 ms (2.56x); conversion at every node 115.62 ms. Including preparation, four invocations reach 1.13x, eight reach 1.57x, and 64 reach 2.37x.

This supports the resident representation on branching graphs, while showing that graph preparation must be amortized. The static B/op operand assumption is explicit; dynamic operands need their packing cost charged per invocation. Full tables and methodology: [branching graph results](../../experiments/npu_backend/branching_graph_results.md).

Next, add graph scheduling and intermediate lifetime analysis to reduce tile copies and peak working set, then test cache-sized graph workloads and branch scheduling. This remains CPU-only software validation; no Qualcomm HTP execution has occurred.


## DAG scheduler and bit-plane lifetime reuse (2027-01-02)

Added \`experiments/npu_backend/test_fp4_graph_scheduler.c\`. It topologically schedules the seven-node branching graph, computes last-use positions, assigns reusable storage slots, and verifies each intermediate against the scalar reference before its slot is recycled.

The scheduler selects the order \`N0, N1, N4, N2, N3, N5, N6\`. It prioritizes independent roots, then ready joins with more live parents. When an input reaches its last consumer, its storage slot can become the destination after the consumer's operands have been copied into the tile input planes.

CPU-only x86_64 and aarch64 qualification passed: [GitHub Actions run 53167419246](https://github.com/pirateal/MatrixFlow/actions/runs/53167419246).

At 1,048,576 lanes, the seven-node graph now needs only three intermediate tile slots instead of seven: 5.51 MB versus 12.85 MB, a 57.14% reduction. The scheduled resident invocation measured 18.96 ms on x86_64 and 10.23 ms on aarch64, approximately 2.42x faster than scalar on both runners (graph preparation excluded). Exact intermediate and final output checks passed.

The maximum ready frontier is three nodes. The current benchmark remains sequential; this frontier indicates potential concurrency, not achieved parallel speedup. Full methodology and results: [graph scheduler report](../../experiments/npu_backend/graph_scheduler_results.md).

Next: benchmark concurrent branch execution against the sequential memory-minimizing schedule, including thread dispatch, synchronization, and the extra live storage required by simultaneous branches.


## Parallel branch execution and persistent workers (2027-01-02)

Added \`experiments/npu_backend/test_fp4_graph_parallel.c\` to compare the compact three-slot sequential schedule with a seven-slot level-scheduled graph. Independent nodes execute in parallel at levels [N0,N1] and [N2,N3,N4]. The benchmark compares per-level pthread creation/join against a persistent three-worker pool with condition-variable dispatch. Thread-pool creation is measured separately; dispatch and synchronization remain inside invocation timing.

Both CPU architectures passed the complete CPU-only workflow and exact per-node output comparisons: [GitHub Actions run 53168151152](https://github.com/pirateal/MatrixFlow/actions/runs/53168151152).

At 1,048,576 lanes:
- x86_64: compact sequential 19.01 ms; persistent pool 18.97 ms (about 0.2% difference, effectively neutral).
- aarch64: compact sequential 11.75 ms; persistent pool 11.00 ms (about 6.9% faster).
- The parallel path requires 12.85 MB of seven-slot storage versus 5.51 MB for compact three-slot execution (2.33x working set).

Per-level thread creation is generally slower due to dispatch overhead. Persistent workers improve ARM performance modestly at the largest size, but do not materially help x86_64. The compact sequential schedule remains the default: it is fast, exact, and uses 57.14% less intermediate storage. Parallelism should be an adaptive option only when the workload is large enough and the additional working set is acceptable.

Full results and method: [parallel graph report](../../experiments/npu_backend/parallel_graph_results.md).

Next: test a persistent pool that splits each large node across tiles, using a cache-aware task-size threshold. This may exploit spare cores without retaining seven full graph outputs.


## Cache-thresholded tile-parallel graph execution (2027-01-02)

Added \`experiments/npu_backend/test_fp4_graph_tile_pool.c\`. This keeps the compact three-slot DAG schedule and parallelizes tile ranges within each node using a persistent three-worker pool. Each worker stages and computes disjoint tiles; a barrier separates dependent graph nodes. A 2,048-tile threshold (131,072 lanes) avoids dispatch for smaller graphs. Pool initialization is measured separately, while per-invocation dispatch and synchronization are included.

CPU-only x86_64 and aarch64 qualification passed, including exact comparison of every intermediate node and the final output: [GitHub Actions run 53168584553](https://github.com/pirateal/MatrixFlow/actions/runs/53168584553).

At 1,048,576 lanes, tile-parallel execution measured 9.57 ms on ARM64 versus 10.60 ms sequential (1.108x), and 15.38 ms on x86_64 versus 16.02 ms sequential (1.042x). Crucially, it preserves the same three-slot 5.51 MB working set; it does not expand to the seven-slot layout required for node-level parallel execution. At 262,144 lanes the gain is small; at 65,536 lanes the threshold avoids worker dispatch.

This is currently the strongest graph-parallel result: moderate speedup at large inputs without increasing intermediate storage. The threshold remains provisional and CPU-runner-specific. Next: sweep tile chunk sizes and worker counts, measure stage costs, and adapt to cache capacity and available cores. Full report: [tile-parallel graph results](../../experiments/npu_backend/tile_parallel_graph_results.md).


## Persistent tile-pool worker and chunk sweeps (2027-01-02)

Parameterized the CPU tile-pool experiment for one through four workers and cyclic static chunks of 64–2,048 64-lane tiles. The sweep executes on both native GitHub runner architectures with exact per-node and final-output checks. The full workflow passed: [run 53169736906](https://github.com/pirateal/MatrixFlow/actions/runs/53169736906).

At 1,048,576 lanes, the best worker-count candidate was three workers on ARM64 (1.088x) and one worker in the pool sweep on x86_64 (1.089x); four workers did not improve over three. With three workers, a 256-tile chunk was best on ARM64 (1.103x) and marginally best on x86_64 (1.073x). Gains at 262,144 lanes were small and inconsistent. Results and caveats are recorded in [tile-parallel graph results](../../experiments/npu_backend/tile_parallel_graph_results.md).

These measurements are preliminary and do not yet justify hard-coded worker selection. The next step is to repeat candidate configurations and build a runtime selector that measures available CPU capacity and graph size, retains sequential fallback for small inputs, and validates that dispatch overhead is amortized. This remains CPU-side scheduler research; Qualcomm HTP execution has not been performed.


## Repeatability check for tile-pool scheduling (2027-01-02)

Repeated the worker/chunk sweep after correcting the benchmark's JSON configuration labels and strict-format diagnostics. The corrected run passed on x86_64 and ARM64: [run 53170075875](https://github.com/pirateal/MatrixFlow/actions/runs/53170075875). Three workers was the best measured configuration in this repeat (1.088x ARM64; 1.035x x86_64 at 1,048,576 lanes), while tile-chunk sizes from 256 to 2,048 were nearly indistinguishable. The first sweep's apparent chunk-size winners were not stable, so no chunk size should be hard-coded based on the initial run. Small workloads still lose to dispatch overhead.

This narrows the next engineering objective: implement a runtime selector with a sequential path for small inputs, bounded worker count for larger inputs, and a repeatable benchmark-driven threshold. It must not treat this runner-specific result as a universal cache or core policy. Full repeated tables and the compile/reporting correction are in the [tile-parallel graph report](../../experiments/npu_backend/tile_parallel_graph_results.md).


## Adaptive dispatch threshold and crossover test (2027-01-02)

Raised the provisional tile-pool dispatch threshold to 8,192 64-lane tiles and added a 524,288-lane crossover case. Both CPU architectures passed the expanded test: [run 53170305760](https://github.com/pirateal/MatrixFlow/actions/runs/53170305760). At 524,288 lanes, the three-worker pool was about 1.096x on ARM64 but only 1.016x on x86_64; at 1,048,576 lanes it was about 1.109x and 1.014x respectively. This supports an architecture-calibrated policy rather than assuming a fixed worker count or universal speedup. Details: [tile-parallel graph results](../../experiments/npu_backend/tile_parallel_graph_results.md).
