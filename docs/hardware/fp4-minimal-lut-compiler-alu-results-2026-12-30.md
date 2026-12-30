# FP4 minimal-LUT compiler and ALU results — 2026-12-30

**Latest validation:** [run 52757683325](https://github.com/pirateal/MatrixFlow/actions/runs/52757683325)  
**Commit tested:** `f7c52915f16334c0b4887ddf808285e40bd9f2d3`  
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
| ADD4 | **0.959×** | **0.576×** |
| XOR4 | **1.005×** | **0.970×** |
| AND4 | **1.009×** | **1.035×** |
| OR4 | **0.989×** | **0.985×** |

Interpretation:

- The compiled XOR/AND/OR operations are effectively at native-operation speed on both architectures in this test.
- The packed carry-lookahead ADD4 is within about 4% of native speed on x86-64.
- ARM64 ADD4 remains slower than native nibble addition (about 1.74× slower at the median). This is a real remaining optimization target.
- These are software implementations on CPU runners. They demonstrate descriptor compilation and packed execution, not physical FPGA-like hardware or a physical cache expansion.

## Composed FP4 control circuit: 2:1 multiplexer

A two-source four-bit multiplexer was added using three LUT2 descriptors: AND the A input with the inverted selector, AND the B input with the selector, then OR the two paths. The low and high FP4 lanes use independent selector bits.

The test exhaustively covers all 256 × 256 packed data-byte pairs and all four selector combinations: **262,144 cases per allocation**. All six x86-64 and ARM64 allocations passed, and the validator now requires the mux-case count in the correctness record.

This gives the fabric a small control primitive in addition to its Boolean LUT library and arithmetic operations.

## FP4 comparator and composed conditional circuit

The comparator evaluates each FP4 nibble as an unsigned 4-bit value and emits less-than, equal, or greater-than flags independently for the two lanes. A selector bit from the comparator drives the LUT-composed mux.

The three-stage circuit performs ADD4, compares the original operands, then selects the sum when A<B or B otherwise. Its scalar-reference comparison exhaustively covers all 65,536 packed input-byte pairs per allocation. The correctness record now requires both `compare_pairs=65536` and `control_circuit_pairs=65536`. All six allocations in run 52757005646 passed this test; the subsequent full candidate-benchmark run also passed all six.

## Packed arithmetic ADD4 candidate

A benchmark-only candidate computes the two FP4 lanes with separate masked byte additions. It is checked byte-for-byte and by checksum against the carry-lookahead implementation, with seven randomized-order repetitions at 256 KiB, 4 MiB and 16 MiB.

Median candidate speedup over the LUT carry network across three fresh allocations (candidate time divided into gate time):

| Working set | x86-64 | ARM64 |
|---|---:|---:|
| 256 KiB | **1.061×** | **2.000×** |
| 4 MiB | **0.937×** | **1.869×** |
| 16 MiB | **1.009×** | **1.890×** |

The packed arithmetic candidate is a strong ARM64 optimization (about 1.89× at 16 MiB) but is not a consistent x86-64 win. It remains a separately measured implementation candidate; the LUT carry network is retained unchanged so the gate-composed implementation remains available and its performance is not misrepresented as native arithmetic.

## Two-lane configurable ALU datapath

The four operations are now selectable independently in each FP4 lane. Each lane receives a 2-bit opcode (0=ADD4, 1=XOR4, 2=AND4, 3=OR4), and a two-level tree of the existing 2:1 LUT muxes selects the operation result. All 16 combinations of low/high lane opcodes are tested against a scalar reference across all 65,536 packed input-byte pairs: **1,048,576 exhaustive cases per allocation**. The latest six-allocation workflow passed on all three x86-64 and all three ARM64 allocations.

This is a combinational configurable datapath, not a clocked register bank. It demonstrates independent per-lane operation control without introducing clock assumptions.

## Cache pipeline after LUT compilation

The fused pipeline was remeasured in the same six-allocation run. The table gives the median of each allocation's best tile from the full sweep.

| Architecture | 16 MiB working set | 64 MiB working set |
|---|---:|---:|
| x86-64 | **2.287×** | **2.240×** |
| ARM64 | **2.204×** | **2.080×** |

These are per-allocation best-tile envelopes, not fixed-tile guarantees. The full sweep and topology-guided candidate remain in the evidence artifacts.

## Evidence

- [Latest six-allocation configurable-ALU validation run 52757683325](https://github.com/pirateal/MatrixFlow/actions/runs/52757683325) — all six jobs passed, including 1,048,576 configurable-ALU cases per allocation.
- [Six-allocation ADD4 candidate run 52757243026](https://github.com/pirateal/MatrixFlow/actions/runs/52757243026) — all six jobs passed.
- [Comparator/control-circuit six-allocation run 52757005646](https://github.com/pirateal/MatrixFlow/actions/runs/52757005646) — all six jobs passed.
- x86-64 allocation 1: [artifact 18242029726](https://github.com/pirateal/MatrixFlow/actions/runs/52757683325/artifacts/18242029726)
- x86-64 allocation 2: [artifact 18243566825](https://github.com/pirateal/MatrixFlow/actions/runs/52757683325/artifacts/18243566825)
- x86-64 allocation 3: [artifact 18243786307](https://github.com/pirateal/MatrixFlow/actions/runs/52757683325/artifacts/18243786307)
- ARM64 allocation 1: [artifact 18243337789](https://github.com/pirateal/MatrixFlow/actions/runs/52757683325/artifacts/18243337789)
- ARM64 allocation 2: [artifact 18244525179](https://github.com/pirateal/MatrixFlow/actions/runs/52757683325/artifacts/18244525179)
- ARM64 allocation 3: [artifact 18244540038](https://github.com/pirateal/MatrixFlow/actions/runs/52757683325/artifacts/18244540038)
