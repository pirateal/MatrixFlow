# MatrixFlow translated-block eligibility policy prototype

Date: 2027-01-02
Branch: `matrixflow-native-kvm-vmm-v1`

## Purpose

The QEMU plugin profile contains complete translated-block instruction lists and execution counts. This prototype adds a conservative, fail-closed policy gate before any future MatrixFlow dispatch. It does not modify QEMU, execute guest instructions, or claim that a block is integrated.

The policy is intentionally narrower than the FP4 adapter's arithmetic opcode set. A guest instruction can be representable as a bit-vector operation and still be ineligible because it changes flags, accesses memory, changes control flow, or has unmodelled architectural effects.

## Current conservative candidate set

- x86-64: register/immediate `mov`, `movabs`, and `nop`. Arithmetic/logical instructions are rejected because their architectural RFLAGS effects are not represented by the current adapter interface.
- AArch64: non-flag-setting `mov`, `add`, `sub`, `eor`, `and`, `orr`, `lsl`, `lsr`, `asr`, `nop`, and supported shifted-register EOR forms (`lsl`/`lsr`/`asr`).
- Memory syntax, branches, flag-setting AArch64 forms, unknown instructions, malformed metadata, and unknown guest ISAs fail closed to QEMU TCG.

A strict Capstone-text decoder now maps the supported AArch64 forms into typed operations, including width and immediate/register operand metadata. The typed subset is executed by the existing FP4 bit-sliced adapter in a transactional 64-lane guest-state harness. The decoder still does not verify instruction bytes or derive the full architectural state from QEMU.

## Reproduction

```sh
cd experiments/hypercloud/tcg_profile
python3 test_matrixflow_tb_eligibility.py
python3 matrixflow_tb_eligibility.py --arch x86_64 --profile profile.jsonl
python3 matrixflow_tb_eligibility.py --arch aarch64 --profile profile.jsonl
```

The profile workflow runs the classifier on both host/guest combinations and rejects every whole mixed-effect translated block. It also records contiguous `safe_windows`: runs of decoded register-only operations inside a TB. These windows are candidate prefixes only; they do not authorize partial dispatch and do not modify QEMU.

Live profile evidence (run `53265913378`): the x86-64 host/AArch64 guest hottest TB is at `0x400670`, executes 3,999,999 times, and contains 17 instructions. Its first eight instructions decode as a pure arithmetic prefix; the following load/store, additional stateful work and conditional branch remain on TCG. The ARM64 host/x86-64 guest profile correctly reports no AArch64 candidate prefix.

The eight-instruction prefix is separately executed as real AArch64 guest machine code under QEMU user-mode TCG on x86-64 and natively on ARM64, and matches the MatrixFlow FP4 batch exactly (run `53265889446`, hash `749148c5fb084bec`). The completion workflow also tests whole-block fallback and decoder fail-closed behaviour.

## Required next engineering gates

1. Replace the fixed disassembly fixture with an operation stream extracted from the live QEMU plugin profile and execute that generated stream through the FP4 batch API.
2. Add instruction-byte or QEMU TCG IR verification and complete architectural register mapping at the selected prefix entry.
3. Define a QEMU-side mid-TB exit/dispatch contract that snapshots state, commits only after successful MatrixFlow execution, and resumes TCG at the first unsupported instruction.
4. Differentially compare full architectural state, including flags and memory, against QEMU.
5. Benchmark complete dispatch including state packing, conversion, synchronization, exit/resume and fallback.

Until the QEMU mid-TB handoff and full state model are implemented, all live execution remains on QEMU TCG. The MatrixFlow FP4 batch is currently a separately invoked executor for a verified eight-operation AArch64 prefix, not a QEMU hot-path dispatch.
