# FP4 logic fabric: LUT gates, ALU and MF4-0 CPU

Date: 2026-12-28  
Branch: `matrixflow-three-architecture-lab`

## Goal

Test whether an FP4-described logic fabric can be composed into conventional digital building blocks and executed efficiently on ordinary server CPUs. The target is CPU/cache execution, not FPGA hardware.

## Gate encoding used in this experiment

A four-bit descriptor stores the truth table of a two-input Boolean gate. The truth-table bit index is `(A << 1) | B`. The four output bits therefore describe all four possible input pairs, and the 16 descriptors cover every possible two-input Boolean function.

| Function | Descriptor |
|---|---:|
| Constant 0 | 0x0 |
| NOT A | 0x3 |
| XOR | 0x6 |
| AND | 0x8 |
| OR | 0xE |
| NAND | 0x7 |
| NOR | 0x1 |
| Constant 1 | 0xF |

This is an explicit four-bit logic encoding for the experiment; it is not IEEE floating-point FP4. It is also not a claim that this is the only or final MatrixFlow gate representation.

## Composed circuits

The code composes the two-input gates into:
- a four-bit ripple-carry adder;
- a four-bit ALU with ADD, XOR, AND and OR, including operation decode and output selection;
- a small instruction-executing test processor, MF4-0.

MF4-0 has four 4-bit registers and 16-bit instructions. Its test program exercises MOVI, ALU operations, conditional jump-if-zero, unconditional jump and HALT. The ALU result is generated through the FP4 gate fabric and compared with a conventional arithmetic reference.

Important scope boundary: MF4-0 is currently a processor *model* whose ALU datapath is gate-fabric evaluated. Its instruction fetch, decode/control, program counter and register storage are host-C state in this first test. A later experiment should express those blocks as gates too before calling it a complete gate-level CPU implementation.

## 64-lane bit-sliced form

Each bit of a 64-bit machine word represents one independent circuit instance. Four words hold a four-bit signal across 64 lanes. The 4-bit ALU is evaluated using 64-bit Boolean operations. A packed tile stores A, B, the two operation bits and the four output planes.

The benchmark compares the reference scalar four-bit ALU with the FP4 LUT2 bit-sliced circuit for identical logical input lanes. Six logical working-set profiles run from 4 KiB to 4 MiB. The result reports:
- logical input footprint and lane count;
- actual scalar or packed tile storage footprint;
- median, minimum and maximum sample time;
- logical lane operations per second;
- matching output checksum.

The packed tile currently occupies 112 bytes for 64 lanes, compared with 256 bytes for four byte arrays holding the same lane count. This is a representation-footprint comparison, not a claim of lossless compression or hardware acceleration by cache itself.

## Validation

The runner performs:
1. all 16 LUT2 descriptor truth tables;
2. all 1,024 combinations of two four-bit ALU operands and four ALU operations;
3. MF4-0 instruction execution against the reference processor model;
4. exact output comparison and checksum matching at every benchmark size.

## First runner result

The first completed run is documented in [FP4_LOGIC_FABRIC_RESULTS_2026-12-28.md](FP4_LOGIC_FABRIC_RESULTS_2026-12-28.md). GitHub Actions run [52275845488](https://github.com/pirateal/MatrixFlow/actions/runs/52275845488) passed the exhaustive checks, CPU comparison, six benchmark profiles and checksum validation.

## Interpretation and limits

The host CPU executes the bitwise instructions. Cache is ordinary CPU cache; it does not become an FPGA LUT fabric or execute autonomously. Runner cache inventory is recorded, but residency is not guaranteed from nominal sizes. Hosted runners are virtualised and may have shared/noisy host resources.

A successful result establishes functional composition and CPU execution for this prototype. It does not establish physical timing closure, clockless silicon, electrical behaviour, or a general-purpose gate-level CPU. It also does not prove that the bit-sliced circuit will outperform native arithmetic on every CPU or workload.

## Experiment sequence

1. **Current:** generic LUT2 gate, 4-bit ALU and MF4-0 ALU datapath.
2. Compile the gate graph as a generic netlist rather than hand-written gate expressions.
3. Express instruction decode, register write-enable, branch muxes and program-counter logic in the same gate representation, producing a genuinely gate-defined tiny CPU.
4. Add full-adder, shifter, comparator, counters, UART/SPI controllers and a small DSP datapath.
5. Compare bit-sliced, packed-nibble, native scalar and SIMD implementations across L1/L2/L3-sized profiles.
6. Add cache-pressure runs, multicore partitioning and cycle/instruction/cache counter collection where the runner permits PMU access.

The design claim should grow only as each block passes exhaustive or property-based verification and measured runner tests.
