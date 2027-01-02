# MatrixFlow translated-block eligibility policy prototype

Date: 2027-01-02
Branch: `matrixflow-native-kvm-vmm-v1`

## Purpose

The QEMU plugin profile contains complete translated-block instruction lists and execution counts. This prototype adds a conservative, fail-closed policy gate before any future MatrixFlow dispatch. It does not modify QEMU, execute guest instructions, or claim that a block is integrated.

The policy is intentionally narrower than the FP4 adapter's arithmetic opcode set. A guest instruction can be representable as a bit-vector operation and still be ineligible because it changes flags, accesses memory, changes control flow, or has unmodelled architectural effects.

## Current conservative candidate set

- x86-64: register/immediate `mov`, `movabs`, and `nop`. Arithmetic/logical instructions are rejected because their architectural RFLAGS effects are not represented by the current adapter interface.
- AArch64: non-flag-setting `mov`, `mvn`, `add`, `sub`, `eor`, `and`, `orr`, `lsl`, `lsr`, `asr`, and `nop`.
- Memory syntax, branches, flag-setting AArch64 forms, unknown instructions, malformed metadata, and unknown guest ISAs fail closed to QEMU TCG.

This list is an eligibility policy fixture, not an instruction decoder or executor. It does not yet validate operand widths, aliasing, register-file mappings, or the actual state-transfer ABI. Passing this gate is therefore necessary but not sufficient for dispatch.

## Reproduction

```sh
cd experiments/hypercloud/tcg_profile
python3 test_matrixflow_tb_eligibility.py
python3 matrixflow_tb_eligibility.py --arch x86_64 --profile profile.jsonl
python3 matrixflow_tb_eligibility.py --arch aarch64 --profile profile.jsonl
```

The profile workflow now runs the classifier on both host/guest combinations and asserts that the hottest translated block is rejected. This protects the observed mixed arithmetic/memory/branch loop from accidental whole-block dispatch. The completion workflow runs synthetic positive and negative tests on x86-64 and ARM64.

## Required next engineering gates

1. Define operand decoding and a typed guest architectural-state representation for one guest ISA at a time.
2. Implement exact semantics for a small candidate block, including register aliasing and all flags/state effects.
3. Add a dispatcher contract that snapshots state, commits only after successful MatrixFlow execution, and otherwise returns to TCG without partial side effects.
4. Differentially compare full architectural state against QEMU for generated states and real guest inputs.
5. Benchmark complete dispatch including state packing, conversion, synchronization and fallback.

Until these gates pass, every real profiled block remains on QEMU TCG. No QEMU hot-path patch or MatrixFlow execution handoff is claimed.
