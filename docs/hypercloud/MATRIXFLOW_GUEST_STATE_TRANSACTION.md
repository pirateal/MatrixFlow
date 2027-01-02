# Transactional guest-state reference harness

Date: 2027-01-02
Branch: `matrixflow-native-kvm-vmm-v1`

`matrixflow_guest_state_txn.c` introduces a typed, bounded reference state for early dispatcher design:

- 32 general-purpose storage slots with an ISA-specific active register count;
- guest PC and opaque flags storage;
- explicit x86-64 versus AArch64 ISA identity;
- typed register/immediate operations with 32- or 64-bit width;
- a transactional executor that evaluates into a private state copy and commits only if every operation is accepted.

The current semantic policy is deliberately strict. x86-64 accepts only MOV/MOVI/NOP because arithmetic/logical instructions alter RFLAGS and the prototype does not model those effects. AArch64 additionally accepts non-flag-setting ADD/SUB/XOR/AND/OR and shifts. No memory, branch, exception, syscall, or helper operation is accepted. The caller supplies the next PC; this is not decoded from a QEMU TB.

The test verifies successful AArch64 integer-state updates, preservation of flags, successful x86-64 move/zero-extension behavior, and all-or-nothing rollback when an unsupported opcode appears after a valid operation. The completion workflow compiles it under strict C11 warnings and executes the test on x86-64 and ARM64; both passed in run `53263650960` with marker `MATRIXFLOW_GUEST_STATE_TXN_PASS`.

This is a scalar C reference and transaction-boundary prototype, not MatrixFlow FP4 execution, not a QEMU dispatcher, and not a full architectural state model. It currently lacks guest-specific condition-code semantics, register aliases/special registers, memory, exceptions, and translation from QEMU's disassembly/TCG representation. The next step is to make a QEMU-side adapter produce this typed operation stream and validate state equivalence before considering execution handoff.
