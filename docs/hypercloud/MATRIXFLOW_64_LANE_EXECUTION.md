# MatrixFlow independent 64-lane execution experiment

Status: qualification pending on Ubuntu x86-64 and ARM64.

## Question

Can the existing bit-sliced FP4 adapter execute one arithmetic dataflow over 64 independent 64-bit values, and does it outperform a scalar loop on ordinary CPU hardware?

## Method

The harness initializes 64 distinct deterministic values, keeps them as 64 bit-sliced lanes, repeatedly applies a three-stage xorshift dataflow, unpacks all 64 outputs, and compares every lane against an independent scalar C reference. The benchmark records scalar and bit-sliced elapsed time on each runner.

This is a single-threaded CPU experiment. The 64 lanes are independent data elements, not OS threads, vCPUs, or 64 physical cores. The test measures the software FP4/LUT adapter, not native FPGA hardware.

## Interpretation

A correctness pass proves independent lane semantics for this operation sequence. Timing is a microbenchmark only: it does not include QEMU state transfer, instruction decoding, translator dispatch, or a full guest workload. A speed ratio below 1 means the bit-sliced path is slower. Even if slower, the result can identify operation patterns and batch sizes worth optimizing.

## Reproducibility

Workflow: [MatrixFlow independent 64-lane CPU qualification](../.github/workflows/matrixflow-64-lane-benchmark.yml).

The workflow runs the same strict C11 test on x86-64 and ARM64 and uploads timing output. No GPU/CUDA is used.

## Measured results (2027-01-02)

Correctness workflow: [run 53271197873](https://github.com/pirateal/MatrixFlow/actions/runs/53271197873). Both x86-64 and ARM64 jobs passed with identical independent-lane output hash `52e1f65c51e40bb8` after 20,000 rounds.

| Host | Scalar | Generic FP4 bit-sliced | Fused FP4 bit-sliced | Fusion gain | Scalar / fused |
|---|---:|---:|---:|---:|---:|
| Ubuntu x86-64 | 0.416 ms | 4.246 ms | 2.260 ms | 1.88× | 0.184× |
| Ubuntu ARM64 | 0.704 ms | 2.730 ms | 2.220 ms | 1.23× | 0.317× |

The fused implementation computes the three-stage xorshift dataflow as three bit-plane passes, avoiding six generic operation calls and their repeated output clearing. It improved the MatrixFlow software path by 1.88× on x86-64 and 1.23× on ARM64. This is a real optimization of the current software fabric.

However, the fused path is still about 5.4× slower than scalar C on x86-64 and 3.2× slower on ARM64 for this small microbenchmark. Therefore, no end-to-end acceleration has been demonstrated. The scalar compiler baseline may also benefit from host SIMD auto-vectorization.

## Interpretation and next experiments

The result confirms 64 independent lane semantics and demonstrates that operation fusion reduces interpreter/dataflow overhead. The next acceleration candidates are:
- compiler-generated AVX2/NEON kernels for the same 64 independent values, as a realistic CPU baseline;
- larger batches and more compute per packed state, amortizing pack/unpack and dispatch costs;
- a generated fused kernel from the typed MatrixFlow operation graph, rather than generic per-op evaluation;
- cache-resident tiled execution and reuse of packed state across multiple operations.

Do not describe this software FP4 path as faster than scalar CPU execution until a fair end-to-end comparison proves it. No OS threads, vCPUs, or physical parallelism are claimed by this test.

## Host-native compiler comparison

A second qualification, [run 53271291501](https://github.com/pirateal/MatrixFlow/actions/runs/53271291501), added a second build using `-O3 -march=native` on each host. Both builds again produced the same hash on all 64 lanes.

| Host | O3 scalar | O3 generic FP4 | O3 fused FP4 | Scalar / generic | Scalar / fused |
|---|---:|---:|---:|---:|---:|
| Ubuntu x86-64 | 0.203 ms | 1.348 ms | 1.919 ms | 0.150× | 0.106× |
| Ubuntu ARM64 | 0.652 ms | 1.979 ms | 2.824 ms | 0.330× | 0.231× |

At `-O3 -march=native`, the generic MatrixFlow kernel improved substantially compared with its `-O2` timing, while the hand-fused variant was slower than the generic kernel on both hosts. This indicates the compiler is already transforming the straightforward loops effectively; our manual fusion inhibits some of those optimizations. The native-optimized MatrixFlow path remains slower than scalar C by roughly 3.0–9.5× in this workload.

**Finding:** operation fusion is not universally beneficial. Keep the fused kernel as an experimental variant, but do not make it the default. The next step is to inspect compiler vectorization/disassembly and compare against explicit host SIMD, then test larger batches and multi-operation reuse before considering any guest-level offload.

## Explicit host SIMD comparison (new qualification)

The benchmark now includes an explicit native SIMD implementation of the same 64-lane xorshift dataflow: four 64-bit lanes per AVX2 vector on x86-64, and two 64-bit lanes per NEON vector on AArch64. The SIMD path is checked lane-by-lane against the scalar reference after the full requested round count. Both baseline and native-optimized builds use `-march=native` so the correct host SIMD path is compiled.

This is the next experiment because it distinguishes a MatrixFlow-specific advantage from ordinary CPU vectorization. Results are pending; no performance conclusion is claimed until both hosted architectures pass and timings are inspected.

### AVX2 / NEON qualification results (2027-01-02)

Workflow: [run 53271767650](https://github.com/pirateal/MatrixFlow/actions/runs/53271767650). Both architectures passed all 64 independent lane comparisons with the same hash, `52e1f65c51e40bb8`, in both compiler builds.

| Host / build | Scalar C | Explicit SIMD | SIMD speed relative to scalar |
|---|---:|---:|---:|
| x86-64, O2 + native | 0.256 ms | 0.280 ms | 0.91× |
| x86-64, O3 + native | 0.234 ms | 0.223 ms | 1.05× |
| ARM64, O2 + native | 0.661 ms | 0.671 ms | 0.98× |
| ARM64, O3 + native | 0.639 ms | 0.640 ms | 1.00× |

The explicit SIMD implementation is approximately tied with the compiler-optimized scalar loop, with only a small x86-64 O3 advantage in this run. The host compiler is already vectorizing the scalar dataflow effectively. In contrast, the generic and fused FP4 bit-sliced implementations remain substantially slower for this workload (roughly 3–10× slower than scalar in these runs).

**Finding:** merely expressing 64 independent integer streams as FP4 bit planes is not an acceleration technique for this workload. The immediate opportunities are not more bit-plane micro-optimizations; they are (a) larger batches that amortize control and packing overhead, (b) workloads with strong cross-lane Boolean structure that maps naturally to LUT2 logic, and (c) cache-resident multi-operation reuse where packed state is not repeatedly unpacked. Next, test those workload shapes against SIMD baselines before integrating any more guest dispatch.
