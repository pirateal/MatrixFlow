# MatrixFlow Emulator Overlay: QEMU TCI and tcg-rs survey

## Objective

Determine whether MatrixFlow can become an alternative execution backend beneath an existing machine emulator/dynamic translator, rather than reimplementing x86 decoding, system emulation, devices and operating-system interfaces.

## Candidates

### QEMU TCG / TCI

QEMU separates guest instruction translation from host execution through its Tiny Code Generator (TCG) intermediate representation. TCI is an interpreter backend for TCG operations. It is the most direct first integration seam: preserve QEMU's x86 frontend, CPU architectural state, memory helpers and system/user-mode emulation, while prototyping a MatrixFlow executor for a deliberately limited subset of TCG operations.

Upstream: https://github.com/qemu/qemu

The survey workflow builds the x86-64 Linux user-mode emulator with TCI enabled and runs a small x86-64 reference executable both natively and under QEMU. Matching output validates the baseline, not a MatrixFlow backend.

### tcg-rs

Rust reimplementation of QEMU's TCG subsystem, with a trait-oriented backend architecture, RISC-V frontend and an x86-64 native code generator. Its backend abstraction may be a cleaner experimental place to add a MatrixFlow target. It is not currently a drop-in x86-64 guest emulator: the surveyed frontend is RISC-V, so adding x86 decoding/translation is a separate project.

Upstream: https://github.com/gevico/tcg-rs

The survey workflow runs its locked workspace test suite and records the exact upstream commit.

### ABC / Yosys

ABC is a logic synthesis and verification tool, useful for Boolean network optimisation and equivalence checking. Yosys provides RTL synthesis infrastructure. These should be investigated as circuit-optimisation/formal-verification collaborators, not mistaken for CPU emulators.

ABC: https://github.com/berkeley-abc/abc  
Yosys: https://github.com/YosysHQ/yosys

## Proposed overlay architecture

```
x86-64 guest binary
        |
QEMU x86 frontend + CPU state + memory/system emulation
        |
TCG intermediate representation
        |
MatrixFlow TCG adapter
        |
FP4 circuit graph / packed FP4 / bit-sliced circuit kernels
        |
Host CPU execution with cache-aware circuit tiles
```

Unsupported operations must remain on QEMU's reference TCI/native backend. The adapter must preserve guest-visible flags, exceptions, memory ordering, precise side effects and helper-call semantics. Start with pure integer operations and differential tests; do not redirect memory operations or privileged/system instructions until their semantics are explicitly covered.

## Short staged plan

1. Build QEMU TCI and tcg-rs on GitHub-hosted runners; record upstream commit IDs and test outcomes.
2. Extract a small, version-pinned TCG operation subset and define a MatrixFlow operation mapping.
3. Implement an isolated adapter prototype for constants, moves, bitwise operations, add/subtract, shifts and comparisons.
4. Differentially compare MatrixFlow results with TCI for exhaustive small-width inputs and randomized 32/64-bit inputs.
5. Only then consider wiring the adapter into a real emulator execution loop.

## Important distinction

A MatrixFlow backend running on an ordinary CPU is still software execution. It may exploit packed FP4 representations, bit slicing, vector operations and cache locality, but it does not physically reconfigure CPU cache SRAM into FPGA routing fabric. Performance must be measured against QEMU TCI and native QEMU TCG, including translation, dispatch, memory and fallback overhead.

## Licensing

MatrixFlow is MIT-licensed. QEMU is GPL-2.0-or-later; tcg-rs declares MIT. Keep the first experiments as independent builds and an adapter interface. Before copying or linking code into a distributed combined binary, review the exact upstream component licenses and resulting distribution obligations. This document is a technical integration assessment, not legal advice.

## Acceptance criteria

- Reproducible runner build with exact upstream commit IDs.
- QEMU TCI can execute an x86-64 reference binary with output identical to native execution.
- tcg-rs workspace tests pass, or failures are captured and classified.
- No claims of MatrixFlow acceleration until the adapter is implemented and measured.
