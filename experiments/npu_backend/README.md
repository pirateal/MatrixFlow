# MatrixFlow fused FP4 ALU accelerator-operation prototype

This is the first concrete custom-operation experiment for the NPU research track.

## What it does

Implements one fused, array-oriented operation:

`Y[i] = ALU(A[i], B[i], OP[i])`

- `A`, `B`, `OP`: unsigned-byte input tensors; only low four bits are used.
- `Y`: unsigned-byte output tensor; only low four bits are meaningful.
- `OP=0`: four-bit addition modulo 16.
- `OP=1`: XOR.
- `OP=2`: AND.
- `OP=3`: OR.

The public C ABI is in `matrixflow_fp4_fused_alu.h`. It allocates no memory and performs no per-gate host dispatch, which makes it a useful kernel boundary for a later QNN User-Defined Operation (UDO) wrapper.

The implementation includes:
1. a compact fused ALU kernel;
2. a second implementation whose adder is explicitly constructed from MatrixFlow LUT2 truth-table primitives;
3. an exhaustive and deterministic randomized C test harness.

This is MatrixFlow's four-bit logic encoding. It is **not** IEEE FP4 floating point and does not claim to be a Qualcomm Hexagon kernel.

## Build and run on ordinary x86/ARM

```sh
cc -O3 -std=c11 -Wall -Wextra -Werror \
  matrixflow_fp4_fused_alu.c test_fused_alu.c \
  -o test_fused_alu
./test_fused_alu
```

Expected markers:
- `EXHAUSTIVE_PASS combinations=1024`
- `RANDOM_PASS elements=65536`
- `ABI_PASS null_and_empty_cases=2`

## Qualcomm HTP integration route

The intended next wrapper is a QNN HTP UDO / Op Package, not a replacement for the physical NPU architecture.

The QNN package would expose one operation with three input tensors and one output tensor, validate their ranks, shapes, data types and quantization parameters, then call an HTP-target implementation of the fused kernel. The host-side package and Hexagon-side implementation must both be built and registered using the exact QNN/QAIRT and Hexagon SDK versions supported by the target SoC.

Qualcomm's current documentation describes generating package scaffolding from an XML OpDef using `qnn-op-package-generator`, then building host and HTP targets. It also notes that HTP Op Packages are not guaranteed to remain backward compatible across SDK versions. Therefore, this repository does not invent a version-independent QNN ABI or check proprietary SDK binaries into the project.

References:
- https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/op_package_gen_example.html
- https://docs.qualcomm.com/nav/home/htp_auto_tutorial_3_la_gvm.html?product=924033590759186372
- https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html
- https://github.com/pytorch/executorch/tree/main/examples/qualcomm/custom_op

## What this proves and does not prove

It proves the fused operation's semantics and portable C ABI against exhaustive input combinations and a second LUT2-based implementation.

It does not prove:
- execution on Qualcomm HTP;
- that a particular SoC supports this custom operation;
- NPU speedup or power efficiency;
- that the four-bit Boolean operation maps efficiently to tensor hardware.

The hardware-backed stage must confirm HTP execution (not CPU fallback), output correctness, compilation/transfer/runtime costs and end-to-end improvement over CPU.
