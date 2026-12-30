# FP4 minimal-LUT compiler and ALU results — 2026-12-30

**Latest validation:** [run 52755164733](https://github.com/pirateal/MatrixFlow/actions/runs/52755164733)  
**Commit tested:** `f003766ee6b33cb1d1f3e8e3f3c989d98b871e52`  
**Branch:** `matrixflow-cache-expansion-fp4-fabric-v2`  
**Result:** all six jobs passed (three fresh x86-64 and three fresh ARM64 allocations).

## Logic compiler

The generic four-minterm LUT2 evaluation was replaced with a 16-entry compiler from each 4-bit truth-table descriptor to its minimal Boolean expression. The compiler covers constants, wires, inversion, XOR/XNOR, AND/NAND, OR/NOR and the asymmetric two-input functions.

The exhaustive test compares the compiled expression with the scalar reference for all 16 truth tables and all 65,536 packed input-byte pairs. Each byte carries two independent FP4 lanes. All six allocations passed.

## Composed FP4 ALU

Four operations are composed from the same FP4 logic representation:

- ADD4: modulo-16 addition in each nibble, using a packed carry-lookahead network.
- XOR4
- AND4
- OR4

Each operation is checked for every pair of packed input bytes: 65,536 pairs per operation, 262,144 operation/input-pair checks total per allocation.

## Throughput comparison

The gate implementation and native reference were measured on 16 MiB arrays with seven randomized-order repetitions. The reported ratio is `native_ms / gate_ms`: 1.0 means equal throughput, above 1.0 means the compiled gate path is faster, and below 1.0 means it is slower.

Median ratios across three fresh allocations:

| Operation | x86-64 median ratio | ARM64 median ratio |
|---|---:|---:|
| ADD4 | **1.000×** | **0.561×** |
| XOR4 | **1.003×** | **0.978×** |
| AND4 | **1.000×** | **1.030×** |
| OR4 | **1.000×** | **1.091×** |

Interpretation:

- The compiled XOR/AND/OR operations are effectively at native-operation speed on both architectures in this test.
- The packed carry-lookahead ADD4 is approximately native speed on x86-64.
- ARM64 ADD4 remains slower than native nibble addition (about 1.78× slower at the median). This is a real remaining optimization target.
- These are software implementations on CPU runners. They demonstrate descriptor compilation and packed execution, not physical FPGA-like hardware or a physical cache expansion.

## Composed FP4 control circuit: 2:1 multiplexer

A two-source four-bit multiplexer was added using three LUT2 descriptors: AND the A input with the inverted selector, AND the B input with the selector, then OR the two paths. The low and high FP4 lanes use independent selector bits.

The test exhaustively covers all 256 × 256 packed data-byte pairs and all four selector combinations: **262,144 cases per allocation**. All six x86-64 and ARM64 allocations passed, and the validator now requires the mux-case count in the correctness record.

This gives the fabric a small control primitive in addition to its Boolean LUT library and arithmetic operations.

## Cache pipeline after LUT compilation

The fused pipeline was remeasured in the same six-allocation run. The table gives the median of each allocation's best tile from the full sweep.

| Architecture | 16 MiB working set | 64 MiB working set |
|---|---:|---:|
| x86-64 | **2.287×** | **2.240×** |
| ARM64 | **2.204×** | **2.080×** |

These are per-allocation best-tile envelopes, not fixed-tile guarantees. The full sweep and topology-guided candidate remain in the evidence artifacts.

## Evidence

- [Latest six-allocation workflow run, including required mux validation](https://github.com/pirateal/MatrixFlow/actions/runs/52755164733)
- x86-64 allocation 1: [artifact 18242079901](https://github.com/pirateal/MatrixFlow/actions/runs/52755164733/artifacts/18242079901)
- x86-64 allocation 2: [artifact 18241868153](https://github.com/pirateal/MatrixFlow/actions/runs/52755164733/artifacts/18241868153)
- x86-64 allocation 3: [artifact 18242937428](https://github.com/pirateal/MatrixFlow/actions/runs/52755164733/artifacts/18242937428)
- ARM64 allocation 1: [artifact 18243585162](https://github.com/pirateal/MatrixFlow/actions/runs/52755164733/artifacts/18243585162)
- ARM64 allocation 2: [artifact 18243255719](https://github.com/pirateal/MatrixFlow/actions/runs/52755164733/artifacts/18243255719)
- ARM64 allocation 3: [artifact 18243525469](https://github.com/pirateal/MatrixFlow/actions/runs/52755164733/artifacts/18243525469)
