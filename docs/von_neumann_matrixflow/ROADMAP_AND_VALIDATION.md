# MatrixFlow von Neumann Architecture — Roadmap and Validation

## Purpose

Reconstruct a conventional stored-program computer as a sequence of independently testable components, then investigate which components benefit from MatrixFlow's multidimensional lattice representation.

The reference machine remains deterministic and conventional in its externally visible behaviour. MatrixFlow is an implementation substrate to be measured against ordinary Boolean logic and synthesized hardware—not an assumption that a matrix representation is automatically smaller, faster, clockless, or lower-power.

## Current recorded baseline

The branch's preceding engineering notes report:

- 8-bit and 16-bit arithmetic validation.
- Full-adder, carry-lookahead, and ALU hierarchy work.
- A parameterized 32-bit and 64-bit prefix-adder implementation using 4-bit cells.
- 100,000 deterministic comparisons per tested width against a scalar/reference result.
- Yosys flattened cell-count observations: ripple adder 48 cells, two-block CLA 60, expanded lookahead 103, 16-bit prefix 138, and hierarchical 8-bit prefix 40.

These are historical reported measurements. Re-run the scripts and preserve tool versions, commands, seeds, and raw outputs before treating them as a reproducible benchmark. Cell count alone is not a complete PPA (power, performance, area) result.

## Next experiment: adder topology bake-off

Compare four implementations under the same interface and test vectors:

1. Ripple carry.
2. Block carry-lookahead (CLA).
3. Brent–Kung prefix.
4. Kogge–Stone prefix.

Keep operand width, signed/unsigned interpretation, reset assumptions, synthesis target, optimization flags, and output constraints identical.

### Required correctness tests

For each width (8, 16, 32, 64):

- Exhaustive testing for 8-bit operands.
- At least 100,000 seeded random operand pairs for wider widths.
- Directed cases: zero, all ones, alternating bits, carry generated at bit 0 and propagated through the full word, no-carry additions, and overflow.
- Compare sum and carry-out against an independently written integer reference.
- Record seed and test-vector count in machine-readable output.

### Required implementation metrics

Record separately:

- Synthesized cell count, grouped by cell type.
- Logic depth / longest combinational path when the synthesis flow can report it.
- Fan-out distribution and maximum fan-out.
- Estimated wire/interconnect burden (prefix node count and connections, plus routed wire length if physical-design tools are available).
- Area and timing from a common target library when available.
- Dynamic and leakage power only when a defined library, activity assumptions, and power flow are available.

Do not compare a raw Yosys generic-cell count with a technology-mapped ASIC or FPGA result as if the units were equivalent.

### MatrixFlow-specific hypothesis

Treat a 4-bit generate/propagate cell as a local lattice operator. Compose local cells through a hierarchy of prefix stages. Test whether the representation can reduce repeated intermediate work or improve locality without increasing fan-out and wiring enough to erase the benefit.

A useful experiment is to compare:

- Flat prefix network.
- Hierarchical 4-bit groups.
- Two-level groups (4-bit local cells, then groups of groups).
- A bit-sliced / packed implementation of the same Boolean equations.

The mathematical result must be exactly identical. Any claimed acceleration must include the cost of packing, unpacking, data movement, and intermediate storage.

## Next architectural milestone: complete a minimal stored-program datapath

After the adder comparison is reproducible, build and verify the following modules with explicit interfaces:

1. **Register file** — fixed-width registers, defined read/write ports, write priority, and reset semantics.
2. **Program counter** — increment, load, branch target, and reset.
3. **Instruction register and decoder** — a small documented instruction format; decode must be total for all bit patterns.
4. **ALU** — add, subtract, bitwise operations, compare, and defined flags.
5. **Memory** — byte-addressed reference model first; document alignment, bounds, and read/write behaviour.
6. **Bus/interconnect** — address, data, control, ready/valid or an explicitly defined equivalent handshake.
7. **Control unit** — deterministic state-transition reference model.
8. **Fetch/decode/execute loop** — execute short programs against a conventional software reference.

Start with a small address space and a minimal instruction set. Avoid adding caches, interrupts, DMA, or speculative execution until the basic machine passes end-to-end tests.

## MatrixFlow mapping strategy

For each module, maintain two implementations:

- **Reference implementation:** ordinary scalar/Boolean semantics, deliberately simple and easy to audit.
- **MatrixFlow implementation:** lattice/tensor representation with explicit encode, transition, and decode functions.

Test equivalence after every transition, not only at final program output. Record the number of lattice elements, bits stored, operations, memory traffic, and conversion overhead.

For sequential components, model state transitions explicitly:

`state_next = F(state_current, inputs)`

A clocked reference machine advances this function on its defined active edge. A MatrixFlow representation may evaluate portions of the transition relation in parallel, but it must preserve the same observable sequencing and hazards. “Clockless” operation is a separate hardware hypothesis requiring an asynchronous circuit protocol and hazard analysis; it is not established by a software simulation.

## Reproducibility checklist

Every experiment should include:

- Exact source revision and command line.
- Python, Yosys, and synthesis-tool versions.
- Fixed random seed and vector count.
- Correctness result and failure reproduction data.
- Raw metric output plus a short human-readable summary.
- CPU-only execution path for portable CI.
- Optional FPGA/ASIC mapping kept separate from CPU simulation results.

## Acceptance criteria

A component is ready to integrate only when:

1. Its interface and semantics are documented.
2. The reference and MatrixFlow versions agree on all directed tests.
3. Randomized tests are deterministic and reproducible.
4. Resource and timing measurements include the full data path.
5. The result does not depend on an unreported assumption or benchmark shortcut.

## Immediate next action

Run the existing adder implementations through one shared test and synthesis harness, then publish the four-topology comparison. Use that result to select the carry network for the ALU before expanding the register file and control path.


## Adder harness: first CPU validation pass

A dependency-free harness now lives at `experiments/von_neumann/adder_topology_benchmark.py`, with its captured output in `experiments/von_neumann/adder_topology_results.json`.

The harness compares ripple carry, 4-bit block CLA, Brent–Kung prefix, Kogge–Stone prefix, and a hierarchical 4-bit MatrixFlow generate/propagate lattice. It checks both sum and carry-out against an independent integer reference at 8, 16, 32, and 64 bits. The 8-bit case exhaustively tests all operand pairs and both carry-in values; wider widths use 10,000 seeded random cases plus directed edge cases. All 20 width/topology combinations passed.

**Important interpretation:** this is functional validation and a Python execution-time baseline only. Python timings do not measure combinational depth, gate delay, power, or physical wiring. The first run also exposed a correctness weakness in older OR/XOR ALU scripts: their carry expression computes per-bit generate/propagate terms but does not implement the complete inter-bit carry chain. Those scripts should not be treated as validated multi-bit adders until corrected and tested against this harness.

Next, translate the five topologies into a common synthesizable RTL interface and run Yosys with identical constraints. Report generic cell counts and logic depth separately from any later FPGA/ASIC technology mapping. Then integrate the best verified carry network into the ALU and begin the register-file/program-counter path.


## Register-file milestone: implementation added

The first stored-state component is now implemented as an 8-register x 8-bit file with two asynchronous read ports, one rising-edge synchronous write port, synchronous active-high reset, and register zero hardwired to zero.

Two representations are maintained:

- Conventional word-oriented storage.
- MatrixFlow transposed bit-plane storage, where each of eight planes contains one bit from each register.

Both contain 56 writable state bits. The MatrixFlow layout is a representation hypothesis; only mapped synthesis and physical-design measurements can show whether it improves mux structure, fan-out, or routing.

Python validation compares both state models after every transition for 20,000 deterministic randomized cycles, plus directed patterns, reset events, zero-register writes, and invalid-address handling. All five Python unit tests pass.

The RTL testbench initially exposed a testbench bug: its read-check task reused the outer test loops' integer variables, corrupting the stimulus sequence. Those loop variables are now local to the task. The RTL testbench has also been extended to instantiate the conventional baseline and compare both read ports against the same expected state. The first GitHub Actions run therefore reports a failure from the earlier testbench revision; the corrected testbench and conventional baseline are committed, but that corrected RTL revision still needs a fresh Actions run.

The CI workflow now includes synthesis statistics for both register-file layouts. No comparative area, timing, or power conclusion is claimed until those synthesis results are available and interpreted with equivalent constraints.
