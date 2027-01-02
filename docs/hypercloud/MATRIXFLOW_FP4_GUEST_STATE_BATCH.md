# MatrixFlow FP4 guest-state batch execution prototype

Date: 2027-01-02
Branch: `matrixflow-native-kvm-vmm-v1`

## What now executes

The guest-state reference harness has two execution paths:

1. A scalar C architectural-state reference path, used as the differential oracle.
2. A 64-lane batched path that reuses the existing `experiments/emulator_overlay/matrixflow_tcg_fp4_adapter.c` bit-sliced LUT/adder implementation.

The FP4 adapter core is exposed to this harness through a compile-time library guard; its standalone command-line test remains unchanged. The guest-state harness maps a bounded typed operation stream into the existing adapter's MOV/MOVI, ADD, SUB, XOR, AND, OR and shift operations. Immediate arithmetic operands are materialized into bit-sliced lanes. Thirty-two-bit operations are masked to guest width, including explicit sign extension for AArch64 32-bit arithmetic right shift.

All 64 guest states are copied to a private candidate array. Each operation is evaluated across the 64 lanes, and the batch is committed only after the entire stream succeeds. An unsupported opcode, invalid width/register, invalid guest state, or unsupported immediate rejects the batch without committing any lane.

## Qualification

Completion workflow run `53264371107` passed on both `ubuntu-24.04` and `ubuntu-24.04-arm`.

A stronger differential test executes the eight-instruction pure arithmetic prefix from the profiled AArch64 hot loop as real guest machine code. On x86-64, the AArch64 guest is cross-compiled and executed through QEMU user-mode TCG; on ARM64, the same guest source is compiled and executed natively. Both guest runs are compared with the MatrixFlow FP4 64-lane batch using the same 64 deterministic input pairs.

The real-guest differential passed on both host architectures in run `53265889446`. The guest and MatrixFlow FP4 batch both produced hash `749148c5fb084bec`, with marker `MATRIXFLOW_REAL_GUEST_FP4_MATCH lanes=64`. The sequence includes shifted-register EOR (LSL/LSR), immediate AND/ADD, 32-bit W-register zero-extension, and register EOR. This proves equivalence for this exact AArch64 instruction sequence and test inputs; it does not prove general AArch64 execution or a QEMU dispatch handoff.

The batch test also compares every register, PC, flags field, ISA and register-count field in all 64 states against 64 independent scalar-reference executions. An unsupported operation after a valid operation verifies whole-batch rollback.

## Exact boundary

This is real execution through the existing MatrixFlow FP4 bit-sliced adapter for a typed AArch64 guest-operation stream, and a real AArch64 guest instruction sequence has been independently executed under QEMU TCG and native ARM64 for differential validation.

It is still not a QEMU translated-block dispatcher. The eight-instruction test stream is decoded from a Capstone-style disassembly fixture into a generated C typed-op array before the FP4 batch test. The fixture matches the pure arithmetic prefix observed at the start of the real hot translated block. The fixture is kept in lockstep with the real guest assembly and its output matches QEMU/native guest execution. The stream is not yet extracted from QEMU's live translated-block IR or decoded from instruction bytes. The tested state model omits memory, condition-code computation, branch targets, exception delivery, privileged state, syscalls, vector registers, and device effects. x86-64 arithmetic remains rejected because RFLAGS semantics are not implemented.

## Next gates

1. Connect the strict AArch64 disassembly-to-typed-op front end to an actual guest execution test and validate operand/register mapping.
2. Decode instruction bytes or consume QEMU TCG IR rather than trusting disassembly text alone.
3. Design the QEMU integration boundary and state snapshot/commit/rollback contract; no QEMU hot path is patched yet.
4. Add memory/flags/branch handling only with dedicated semantic tests.
5. Benchmark full packing, FP4 execution, unpacking, dispatch and fallback overhead against QEMU TCG and scalar C.


## Live QEMU profile extraction

The profile workflow now records raw instruction bytes alongside disassembly, selects the same eight-op prefix from a live AArch64 translated block, and emits both the typed MatrixFlow stream and a byte-verified QEMU dispatch config. The live profile-to-FP4 comparison passed in run `53268258935`: TB `0x4008b0`, prefix start `0x4008b4`, TCG resume `0x4008d4`, 64 lanes, hash `749148c5fb084bec`.

This establishes that the typed stream can be generated from a real QEMU profile rather than only from a checked-in fixture. It still does not by itself prove QEMU invokes MatrixFlow; the separate translator patch must pass its guest-level dispatch test before that claim is made.
