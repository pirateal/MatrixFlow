# MatrixFlow FP4 full-path and resident-pipeline results

Date: 2027-01-02
Branch: \`matrixflow-npu-heterogeneous-research-v1\`
Latest full x86/ARM qualification: https://github.com/pirateal/MatrixFlow/actions/runs/53165206037

## One-operation end-to-end check

The first end-to-end benchmark times bit-sliced tile allocation, input packing, one ALU pass, output unpacking and release. Scalar input/output buffers are preallocated outside its timed region, so this first comparison is intentionally conservative toward the bit-sliced path rather than a perfectly symmetric allocation comparison.

At 1,048,576 four-bit lanes:

| Architecture | Scalar | Bit-sliced full path | Relative speed |
|---|---:|---:|---:|
| x86_64 | 6.13 ms | 33.64 ms | 0.182x |
| aarch64 | 3.61 ms | 16.11 ms | 0.224x |

All six tested sizes (1,024 through 1,048,576 lanes) produced exact output equality and matching checksums. One operation is not enough to amortize conversion into and out of bit planes.

## Resident-layout dependent pipeline

The next benchmark uses reusable working buffers allocated outside both timed regions. It times:
- scalar: copy initial state, execute N dependent ALU stages;
- bit-sliced: pack once, execute N dependent ALU stages while retaining the result in bit planes, unpack once.

No conversion occurs between bit-sliced stages. Inputs and operation selectors are the same for both implementations. Seven repetitions are measured and the median is reported. The output is compared byte-for-byte and by checksum after every repetition.

### 1,048,576 lanes

| Dependent stages | x86_64 speedup | aarch64 speedup |
|---:|---:|---:|
| 1 | 0.183x | 0.228x |
| 2 | 0.347x | 0.406x |
| 4 | 0.674x | 0.805x |
| 8 | 1.326x | 1.559x |
| 16 | 2.583x | 2.896x |
| 32 | 5.024x | 5.135x |

At 32 stages:
- x86_64: scalar 219.18 ms; bit-sliced pack + 32 stages + unpack 43.62 ms.
- aarch64: scalar 103.68 ms; bit-sliced pack + 32 stages + unpack 20.19 ms.

The break-even point is between four and eight dependent stages in this benchmark. At eight stages, both architectures are already faster end-to-end. At 32 stages, both are about 5.1x faster.

The same trend appeared at 65,536 and 262,144 lanes. All tested pipeline depths and sizes passed exact output comparison on both architectures.

## Interpretation and limits

This is the strongest result so far for the CPU bit-sliced MatrixFlow representation: the benefit appears when data remains in the packed representation across a chain of operations, rather than being converted for every isolated operation. It supports further work on fused pipelines and cache-resident layouts.

These are CPU software measurements on GitHub x86_64 and aarch64 runners. They are not Qualcomm NPU measurements, not physical 64-core hardware, and not evidence of FPGA reconfiguration. The benchmark uses a repeated dependent four-bit ALU operation with fixed per-lane B and operation selectors; it does not yet model arbitrary graph fan-out, mixed operators, distributed transfer, or real application workloads. Runner hardware and load can affect timings.

## Next engineering step

Build a graph-level fused tile pipeline with more than one operation type and explicit intermediate reuse, then compare:
1. scalar stage-by-stage arrays;
2. bit-sliced stage-by-stage with conversions between stages;
3. bit-sliced resident fused pipeline with one pack and one unpack.

Only after that comparison should the same tensor contract be mapped into a Qualcomm QNN custom-op package. Actual HTP execution still requires a supported Qualcomm device and matching SDK/toolchain.
