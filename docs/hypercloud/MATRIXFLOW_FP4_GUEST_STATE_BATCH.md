# MatrixFlow FP4 guest-state batch execution prototype

Date: 2027-01-02
Branch: `matrixflow-native-kvm-vmm-v1`

## What now executes

The guest-state reference harness now has two execution paths:

1. A scalar C architectural-state reference path, used as the differential oracle.
2. A 64-lane batched path that reuses the existing `experiments/emulator_overlay/matrixflow_tcg_fp4_adapter.c` bit-sliced LUT/adder implementation.

The FP4 adapter's core is exposed to this harness through a compile-time library guard; its standalone command-line test remains unchanged. The guest-state harness maps a bounded typed operation stream into the existing adapter's MOV/MOVI, ADD, SUB, XOR, AND, OR and shift operations. Immediate arithmetic operands are materialized into bit-sliced lanes. Thirty-two-bit operations are masked to guest width, including explicit sign extension for AArch64 32-bit arithmetic right shift.

All 64 guest states are copied to a private candidate array. Each operation is evaluated across the 64 lanes, and the batch is committed only after the entire stream succeeds. An unsupported opcode, invalid width/register, invalid guest state, or unsupported immediate rejects the batch without committing any lane.

## Qualification

Completion workflow run `53264371107` passed on both `ubuntu-24.04` and `ubuntu-24.04-arm`.

Both architectures emitted:

- `MATRIXFLOW_GUEST_STATE_TXN_PASS commit=atomic reject=rollback flags=preserved immediate=checked`
- `MATRIXFLOW_GUEST_STATE_FP4_BATCH_PASS lanes=64 differential=scalar exact=state`
- Native VMM self-test pass for the corresponding host architecture.

The batch test compares every register, PC, flags field, ISA and register-count field in all 64 states against 64 independent scalar-reference executions. It also injects an unsupported operation after a valid operation and verifies whole-batch rollback.

## Exact boundary

This is now real execution through the existing MatrixFlow FP4 bit-sliced adapter for a typed, synthetic guest-operation stream. It is not merely a policy classifier or scalar-only reference.

It is still not a QEMU translated-block dispatcher. The stream is authored as typed test operations; it is not yet decoded from QEMU's TCG IR or guest disassembly. The tested state model omits memory, condition-code computation, branch targets, exception delivery, privileged state, syscalls, vector registers, and device effects. x86-64 arithmetic remains rejected because RFLAGS semantics are not implemented.

The existing real guest profiles currently contain hot blocks with memory/control-flow effects, which must remain on QEMU TCG. Do not infer that the current batch prototype accelerates those profiles or any whole guest workload.

## Next gates

1. Add a strict decoder from a small, explicit QEMU/Capstone instruction subset into the typed operation stream; unknown encodings fail closed.
2. Differentially validate decoded instruction sequences against an independent guest ISA reference, including width and alias semantics.
3. Design the QEMU integration boundary and state snapshot/commit/rollback contract; no QEMU hot path is patched yet.
4. Add memory/flags/branch handling only with dedicated semantic tests.
5. Benchmark full packing, FP4 execution, unpacking, dispatch and fallback overhead against QEMU TCG and scalar C.
