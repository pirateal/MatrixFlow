# AArch64 guest instruction decoding boundary

Date: 2027-01-02
Branch: `matrixflow-native-kvm-vmm-v1`

`matrixflow_guest_decode.py` converts a deliberately small subset of Capstone-style AArch64 disassembly text into typed operation records consumed by the guest-state prototype.

Supported forms:

- `mov` register-to-register and small immediate moves;
- non-flag-setting `add`, `sub`, `eor`, `and`, and `orr`, with register or immediate third operand;
- immediate `lsl`, `lsr`, and `asr`;
- shifted-register `eor` with `lsl`, `lsr`, and `asr`.
- `nop`.

The output records destination/source register indices, 32/64-bit width, immediate value, and whether the third operand is immediate. Register 31 aliases, SP, ZR, mismatched operand widths, flag-setting mnemonics, memory operations, branches, unsupported immediate forms, and unknown instructions are rejected.

The real-profile eligibility classifier invokes this decoder for AArch64 TBs. Whole-block dispatch remains disabled if any instruction is unsupported; contiguous decoded runs are retained separately as `safe_windows` candidate descriptors. Memory, branches and other unsupported instructions stay on QEMU TCG.

The completion workflow decodes the eight-instruction arithmetic prefix used by `matrixflow_aarch64_guest_block.c` into a generated C header and executes it through the FP4 bit-sliced adapter. The same guest assembly is executed under QEMU user-mode TCG on x86-64 and natively on ARM64. All 64 results match exactly: `749148c5fb084bec` (run `53265889446`).

The profile workflow goes further: the QEMU plugin records the live guest disassembly and raw instruction bytes. `matrixflow_profile_stream.py` selects the exact prefix from a live TB, emits the typed C stream, and emits a byte-guard config. Run `53268258935` passed live extraction and FP4 comparison with TB PC `0x4008b0`, MatrixFlow entry PC `0x4008b4`, and TCG resume PC `0x4008d4`, again with hash `749148c5fb084bec`.

Important limitation: typed operations are derived from disassembly text, with raw instruction bytes used as an independent runtime code-match guard. This is not a general binary decoder or full architectural-state model. The byte-verified QEMU mid-TB dispatch patch has been added as an experiment, but it is not considered qualified until the patched QEMU guest run confirms helper invocation, exact resume, and matching output.
