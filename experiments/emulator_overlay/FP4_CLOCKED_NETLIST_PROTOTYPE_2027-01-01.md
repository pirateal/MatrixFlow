# FP4 Clocked Netlist Prototype

Date: 2027-01-01  
Branch: `matrixflow-clocked-multidimensional-fabric-v1`

## Purpose

Move beyond the first hard-coded clocked lattice recurrence toward a configurable logical digital fabric. This first increment introduces two-input FP4 truth-table cells and edge-triggered register state.

## Implemented

- A 4-bit descriptor represents any of the 16 possible two-input Boolean functions.
- A small ordered LUT netlist evaluates combinational cells.
- DFF-like state elements have data inputs, clock enable, and synchronous reset value.
- Each logical tick evaluates combinational logic from the current state, computes every register's next value, and only then commits all registers. This avoids order-dependent in-place state updates.
- A 4-bit binary counter is built from LUT2 cells and four register elements.
- Counter checks cover 256 rising edges (16 complete wraps) and a synchronous reset.
- A disabled clock-enable register is checked to hold its previous value.
- CI workflow targets Ubuntu 24.04 x86-64 and ARM64.

## Local verification

Compiled with:

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror -pedantic \
  experiments/emulator_overlay/matrixflow_fp4_clocked_netlist.c \
  -o fp4_clocked_netlist
./fp4_clocked_netlist
```

Observed local result:

```
lut=PASS counter=PASS enable_hold=PASS status=PASS
```

## Scope and limitations

This is a logical synchronous circuit simulator executed by the host CPU. It does not generate a physical clock, implement FPGA routing fabric, or bypass host CPU scheduling and frequency limits.

The initial netlist is a small C prototype, not yet a general-purpose HDL/compiler. LUT cells are evaluated in declared topological order. Reset is synchronous and global for this prototype. Asynchronous reset, multiple independent clock domains, clock-domain crossing, multidimensional placement/routing, and packed multi-lane execution remain future work.

The previous multidimensional fabric experiment demonstrated exact packed/scalar state agreement on x86-64 and ARM64 for 1D/2D/3D/6D layouts. This new prototype tests configurable LUT and register semantics separately; it does not yet combine the compiler with the multidimensional lattice.

## Next qualification steps

1. Add explicit register reset/enable priority tests and a shift register / LFSR.
2. Add netlist validation (wire bounds, unique drivers, cycle detection, fanout).
3. Compile the same netlist to 1D/2D/3D/6D placement and compare logical output traces.
4. Add packed 64-lane evaluation and differential tests against scalar lanes.
5. Benchmark against optimized scalar and SIMD implementations, not only byte-per-bit references.
