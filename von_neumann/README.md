# MatrixFlow Von Neumann Architecture

A hardware-engineering research branch exploring whether the functional components of a conventional stored-program computer can be represented and executed using MatrixFlow multidimensional structures.

**Branch:** `mf-von-neumann-architecture`  
**Baseline:** `mf-npu/olmoe-expert-v1`

## Objective

Build a complete, testable classical reference computer first, then replace or augment each component with MatrixFlow representations while preserving exact architectural behaviour.

This is not a claim that clockless operation or energy savings have already been achieved. The project separates:
1. **Functional equivalence** — exact instruction, state and memory behaviour.
2. **MatrixFlow representation** — multidimensional state, logic and dataflow encodings.
3. **Execution implementation** — CPU reference, optimized CPU kernels, FPGA/RTL and eventually physical circuits.
4. **Measured benefit** — latency, throughput, energy, area, memory traffic and correctness against the baseline.

## Hardware blocks to reproduce

- Main memory and address/data/control paths
- Program counter, instruction register and decoder
- Register file and status flags
- ALU: add, subtract, Boolean operations, shifts, compare
- Control unit and sequencing
- Load/store and bus interface
- Stack, branches, interrupts and I/O
- Clocked baseline, then event-driven/local-handshake alternative
- Cache and memory hierarchy
- Optional DMA and peripheral controllers

## First milestone

The initial deliverable is the architecture specification and a small deterministic CPU reference. The reference is the golden model against which MatrixFlow implementations will be checked.

See:
- [Architecture and component mapping](ARCHITECTURE.md)
- [Research roadmap and acceptance tests](ROADMAP.md)
- [Golden-model simulator](reference/)

## Engineering rule

Never call a representation “faster”, “clockless”, “lossless” or “lower power” without a reproducible measurement and a clearly defined comparison. Keep conventional behaviour as the correctness oracle throughout.
