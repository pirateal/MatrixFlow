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

The eight-instruction prefix is separately executed as real AArch64 guest machine code under QEMU user-mode TCG on x86-64 and natively on ARM64, and matches the MatrixFlow FP4 batch exactly (run `53265889446`, hash `749148c5fb084bec`).

The profile workflow now records raw instruction bytes as well as disassembly. The live profile-stream extractor selects the exact eight-op prefix, emits the typed C operation stream and a separate QEMU dispatch config containing the source TB PC, prefix start PC, TCG resume PC, and eight expected instruction words. Run `53268258935` passed this complete live-profile-to-FP4 comparison: TB `0x4008b0`, MatrixFlow entry `0x4008b4`, TCG resume `0x4008d4`, 64 lanes, hash `749148c5fb084bec`. The completion workflow also tests whole-block fallback and decoder fail-closed behaviour.

## Required next engineering gates

1. [x] Extract typed operations and instruction-byte guards from a live QEMU plugin profile; execute the extracted stream through the FP4 batch API.
2. [x] Establish exact source TB, prefix entry and TCG resume PCs for the eight-op AArch64 prefix.
3. [ ] Build and qualify the QEMU-side mid-TB dispatch patch. The experimental patcher, helper and byte-match translator hook are implemented; live build/guest qualification is pending.
4. Differentially compare full architectural state, including flags and memory, against QEMU for broader instruction classes.
5. Benchmark complete dispatch including state packing, conversion, synchronization, exit/resume and fallback.

The separate live-profile-to-FP4 execution path is verified. The QEMU mid-TB patch is still experimental until the patched QEMU build proves that it invokes the helper, resumes at the recorded PC, and produces the same guest result. No performance improvement is claimed.
