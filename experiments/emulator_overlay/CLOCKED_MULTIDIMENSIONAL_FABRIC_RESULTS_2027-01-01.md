# MatrixFlow Clocked Multidimensional Fabric — First Results

Date: 2027-01-01  
Workflow: https://github.com/pirateal/MatrixFlow/actions/runs/52987406733  
Branch: `matrixflow-clocked-multidimensional-fabric-v1`

## Objective

Test whether MatrixFlow can represent a synchronous programmable-logic-style fabric with:
- deterministic logical clock edges,
- separate clock-enable domains,
- register state and pipeline state,
- local multidimensional neighbour routing,
- 64 independent bit lanes packed into each host word.

This is a software model executed by the host CPU. The clock is a logical scheduler event; no physical clock is generated and no CPU clock/frequency limit is bypassed.

## Fabric model

Each lattice site stores two 64-bit words:
- current register state `Q`,
- pipeline register state `P`.

Each bit lane is an independent copy of the same small Boolean circuit. At a logical rising edge, the circuit computes:
- `D = (Q AND neighbour_axis_0) XOR (neighbour_axis_last OR P)`
- `P_D = Q XOR neighbour_axis_middle`

The register transition captures D and P_D only when that site's clock-enable domain is enabled. Domain 0 updates every logical edge; domain 1 updates on even-numbered edges. This exercises synchronous enables without constructing unsafe combinationally gated clocks. The lattice uses wraparound neighbour routing on each dimension.

The same circuit is implemented twice:
1. packed MatrixFlow-style representation: 64 parallel circuit lanes in two uint64 words per site;
2. scalar reference: one byte per signal per lane.

Both execute 80 logical edges. Every final register and pipeline bit is included in a checksum comparison after reconstructing the scalar lanes into the same packed words.

## Architectures and results

Both GitHub runner jobs passed all four layouts and exact differential checks.

### x86-64

Runner-reported cache: 2 MiB L2 (2 instances), 32 MiB L3 (1 instance).

| Layout | Sites | Logical state bits | Packed time | Scalar time | Packed speedup |
|---|---:|---:|---:|---:|---:|
| 1D: 4096 | 4,096 | 524,288 | 3.260 ms | 15.812 ms | 4.85× |
| 2D: 64×64 | 4,096 | 524,288 | 3.262 ms | 17.334 ms | 5.32× |
| 3D: 16×16×16 | 4,096 | 524,288 | 3.267 ms | 17.211 ms | 5.27× |
| 6D: 4×4×4×4×4×4 | 4,096 | 524,288 | 3.264 ms | 17.191 ms | 5.27× |

### ARM64

Runner-reported cache: 12 MiB L2 (4 instances), 96 MiB L3 (1 instance).

| Layout | Sites | Logical state bits | Packed time | Scalar time | Packed speedup |
|---|---:|---:|---:|---:|---:|
| 1D: 4096 | 4,096 | 524,288 | 2.825 ms | 8.855 ms | 3.13× |
| 2D: 64×64 | 4,096 | 524,288 | 2.854 ms | 8.737 ms | 3.06× |
| 3D: 16×16×16 | 4,096 | 524,288 | 2.840 ms | 8.969 ms | 3.16× |
| 6D: 4×4×4×4×4×4 | 4,096 | 524,288 | 2.841 ms | 8.765 ms | 3.09× |

All 8 profiles produced exact checksum matches. The result is stable across these four coordinate layouts because each has the same number of sites and the same neighbour operation count.

## Storage and interpretation

The packed representation stores two 64-bit words per site: 65,536 bytes total for 4,096 sites. The scalar reference stores two byte arrays for 64 lanes per site: 524,288 bytes. Thus the packed state representation is 8× smaller.

The measured speedups are for this particular bitwise circuit and byte-per-bit scalar reference. They are not a comparison against a hand-vectorized or bit-packed scalar implementation, FPGA hardware, or QEMU. They do not prove a general speedup for arbitrary logic.

The important new result is architectural: a single deterministic logical clock scheduler can advance a stateful multidimensional circuit while each host word performs the same Boolean transition for 64 independent lanes. The exact behaviour is verified on both x86-64 and ARM64.

## What this does and does not establish

**Established**
- Logical rising-edge scheduling and synchronous clock-enable behaviour.
- Persistent register and pipeline state.
- Local wraparound neighbour routing in 1D, 2D, 3D and 6D.
- 64-lane bit-parallel execution.
- Exact differential agreement with a scalar reference on x86-64 and ARM64.
- 8× smaller state storage than the byte-per-bit scalar reference.

**Not established**
- Physical clock generation or physical timing closure.
- FPGA-equivalent LUT/flip-flop/routing resources.
- Multiple asynchronous clock domains or metastability behaviour.
- General speedup against optimized scalar/SIMD implementations.
- QEMU TCG integration or OpenIndiana boot acceleration.

## Next experiments

1. Introduce configurable FP4 LUT truth tables as the combinational logic primitive, rather than hardcoding this Boolean recurrence.
2. Add explicit D flip-flop variants: reset/set, enable, edge polarity, and multi-bit registers.
3. Add a circuit netlist and routing compiler so the same design can be placed in 1D/2D/3D/6D layouts.
4. Add a multi-phase logical clock scheduler, deterministic event ordering and clock-domain crossing synchronizers. Model asynchronous domains separately; do not pretend a scheduler eliminates metastability in physical hardware.
5. Compare against optimized scalar C and native SIMD, with identical packed storage, to isolate the benefit of the MatrixFlow execution model from the benefit of bit packing.
6. Scale the fabric beyond 4,096 sites and measure L1/L2/L3 capacity transitions, memory traffic and host hardware counters where available.
7. Only after these tests, connect a selected fabric execution kernel to QEMU TCG as an optional backend for eligible hot blocks.

## Engineering conclusion

This is a successful first prototype of a **clocked, cache-resident, multidimensional logic fabric model**. It advances beyond a stateless virtual CPU representation: the fabric now has logical clock edges, enabled state transitions, persistent pipeline registers and multidimensional neighbour connectivity. The next milestone is to replace the fixed Boolean recurrence with a programmable FP4 LUT/netlist fabric.


## Programmable FP4 sequential-cell qualification

Follow-up workflow: https://github.com/pirateal/MatrixFlow/actions/runs/52989642602

The follow-up added `experiments/emulator_overlay/matrixflow_fp4_sequential_cells.c` and extended the x86-64/ARM64 workflow. Both jobs passed.

Verified on both architectures:
- All 16 possible two-input Boolean truth tables using 4-bit LUT descriptors.
- A 4-bit binary counter evaluated across 64 packed lanes for 257 logical edges.
- Synchronous reset, with reset taking priority over clock enable.
- Clock-enable hold behaviour during disabled edges.
- A 4-bit shift register.
- A 4-bit LFSR with feedback.
- Simultaneous next-state evaluation from the old register snapshot before committing new state.

The sequential test output was identical in meaning on both hosts:
`{"status":"PASS","lut_truth_tables":16,"register_lanes":64,"counter_cycles":257,"sequential_tests":["4-bit counter","clock enable","synchronous reset","shift register","4-bit LFSR"]}`

The multidimensional fabric test also passed in the same run. It compared the packed and byte-per-lane implementations exactly for 1D, 2D, 3D and 6D geometries. In this later run, the packed implementation measured 2.58–2.61× faster than the simple scalar reference on x86-64 and 2.99–3.04× on ARM64. These remain comparisons against the byte-per-lane reference, not optimized SIMD.

This is still a set of verified sequential primitives and test circuits, not yet a general netlist compiler. The next engineering step is to combine the programmable LUT cells and register descriptors into one reusable netlist representation, then map that same netlist onto the multidimensional layouts.
