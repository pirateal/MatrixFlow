# MatrixFlow TCG / FP4 Adapter Prototype Results — 2026-12-28

## Run identity

- Branch: matrixflow-three-architecture-lab
- Source commit: 7a50e68dc351815cff1f75bc033e0fc61f7f8cf6
- Workflow: https://github.com/pirateal/MatrixFlow/actions/runs/52280375996
- Result: PASS
- Artifact: https://github.com/pirateal/MatrixFlow/actions/runs/52280375996/artifacts/18044276830

## Runner

- CPU: Intel Xeon Platinum 8370C, Microsoft-hosted virtual machine
- Exposed logical CPUs: 4 (2 cores, 2 threads/core as reported)
- L1 data: 48 KiB per reported instance
- L1 instruction: 32 KiB per reported instance
- L2: 1.25 MiB per reported instance
- L3: 48 MiB shared as reported
- AVX2 and AVX-512 feature flags were exposed; the current prototype does not explicitly use AVX intrinsics.

These are virtual-machine-visible properties, not a claim of exclusive access to a physical CPU.

## Correctness results

- All 16 LUT2 truth-table descriptors passed.
- All 14 operation mappings passed differential testing:
  MOV, MOVI, AND, OR, XOR, ADD, SUB, SHL, SHR, SAR, EQ, NE, ULT, SLT.
- 1,000 deterministic randomized batches × 14 operations × 64 lanes = 896,000 64-bit lane cases.
- Compiler: cc, -O3 -march=native -std=c11 -Wall -Wextra -Werror.
- Output: both correctness records reported PASS; workflow completed successfully.

## What this establishes

It establishes that the standalone 64-lane bit-sliced FP4 evaluator reproduces the scalar C semantics for the tested operation subset on the runner.

It does **not** yet establish:
- QEMU TCG ABI integration or execution of real translated guest blocks;
- x86 architectural flags, exceptions, memory ordering, atomics or helper-call semantics;
- a speedup over QEMU TCI or native TCG;
- any physical reconfiguration of CPU cache SRAM or hardware logic.

The next experiment should measure packing, operation execution and unpacking separately, then compare complete batch throughput against scalar execution. Only after that should the normalized operation stream be connected to QEMU's TCG translator output.
