# MatrixFlow mixed-operation resident FP4 pipeline results

Date: 2027-01-02
Branch: \`matrixflow-npu-heterogeneous-research-v1\`
GitHub Actions: https://github.com/pirateal/MatrixFlow/actions/runs/53165465214

## What was tested

Three implementations execute the same dependent sequence of four-bit ALU operations. Every stage has its own per-lane B operand and operation selector (ADD modulo 16, XOR, AND or OR), so this is not simply repeating one fixed operation.

1. **Scalar:** N dependent stages over byte-per-element arrays.
2. **Bit-sliced conversion at every stage:** pack A/B/op, execute one stage, unpack, then repeat for the next stage.
3. **Resident bit-sliced:** pack initial A once, retain intermediate state in bit planes, execute all stages, unpack once at the end.

All stage B/op inputs are generated identically for each path. For the resident path, the per-stage B/op constants are prepacked into the graph workspace before timing. This models static graph operands/weights that can be transformed once during graph preparation and reused. The benchmark therefore reports execution latency after that preparation; if these operands are dynamic on every invocation, their packing cost must be added.

Seven repetitions were measured; medians are reported. All outputs were checked byte-for-byte and by checksum after every repetition.

## Results at 1,048,576 lanes

| Stages | x86_64 resident vs scalar | aarch64 resident vs scalar | x86_64 conversion-each-stage vs scalar | aarch64 conversion-each-stage vs scalar |
|---:|---:|---:|---:|---:|
| 4 | 1.402x | 1.565x | 0.173x | 0.210x |
| 8 | 2.684x | 2.908x | 0.174x | 0.211x |
| 16 | 4.895x | 5.237x | 0.174x | 0.224x |
| 32 | 8.324x | 8.225x | 0.174x | 0.223x |

At 32 stages:
- x86_64: scalar 181.85 ms; bit-sliced resident pack + 32 stages + unpack 21.85 ms; conversion at every stage 1,047.11 ms.
- aarch64: scalar 113.91 ms; bit-sliced resident pack + 32 stages + unpack 13.85 ms; conversion at every stage 510.06 ms.

The resident implementation is faster than scalar even at four stages in all tested sizes. At 1,048,576 lanes and four stages, resident speedup was 1.40x on x86_64 and 1.57x on aarch64. At 32 stages, speedup was about 8.2x on both architectures.

The conversion-every-stage path is approximately 4.5–5.8 times slower than scalar in these tests. Repacking and unpacking each intermediate stage destroys the benefit.

## Validation scope

- Native x86_64 and aarch64 GitHub runners.
- 65,536, 262,144 and 1,048,576 lanes.
- 4, 8, 16 and 32 dependent mixed-operation stages.
- Exact output equality across all three implementations.
- The full existing backend contract, fused FP4 C ABI, exhaustive LUT2/ALU checks, MF4-0 core check and prior end-to-end tests also passed in the same workflow.

## Interpretation and limits

This is evidence that a MatrixFlow bit-sliced execution representation can be useful for multi-stage CPU workloads when intermediate values remain resident and stage operands are static/preformatted. It is not a universal speedup claim. Dynamic operands, graph compilation/prepacking, arbitrary graph fan-out, memory pressure, cache effects, and distributed movement still need separate accounting.

These are CPU-only software tests, not Qualcomm NPU measurements, not physical 64-core hardware, and not FPGA reconfiguration. The operation is a four-bit Boolean/ALU model, not IEEE FP4 floating point.

## Next step

Measure the graph-preparation/prepacking cost explicitly and amortize it across repeated invocations. Then add a mixed graph with branches/fan-out and stage fusion boundaries, and compare cache working sets and full invocation latency. Only then is it worth lowering a concrete operation graph into a Qualcomm QNN custom-op package.
