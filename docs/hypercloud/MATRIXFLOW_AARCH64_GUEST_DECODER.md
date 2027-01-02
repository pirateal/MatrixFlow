# AArch64 guest instruction decoding boundary

Date: 2027-01-02
Branch: `matrixflow-native-kvm-vmm-v1`

`matrixflow_guest_decode.py` converts a deliberately small subset of Capstone-style AArch64 disassembly text into typed operation records consumed by the guest-state prototype.

Supported forms:

- `mov` register-to-register and small immediate moves;
- non-flag-setting `add`, `sub`, `eor`, `and`, and `orr`, with register or immediate third operand;
- immediate `lsl`, `lsr`, and `asr`;
- `nop`.

The output records destination/source register indices, 32/64-bit width, immediate value, and whether the third operand is immediate. Register 31 aliases, SP, ZR, mismatched operand widths, flag-setting mnemonics, memory operations, branches, unsupported immediate forms, and unknown instructions are rejected.

The real-profile eligibility classifier invokes this decoder for AArch64 TBs and attaches typed operations only when every instruction in the block decodes. If any instruction is unsupported, the whole block is marked for TCG fallback and the partial typed-op list is discarded.

The completion workflow now decodes the exact eight-instruction arithmetic-prefix fixture used by `matrixflow_aarch64_guest_block.c` into a generated C header, compiles that operation stream into the guest-state harness, and runs it through the existing FP4 bit-sliced adapter. The same guest assembly is executed under QEMU user-mode TCG on x86-64 and natively on ARM64. All 64 results match exactly: `749148c5fb084bec` (run `53265889446`). The eight decoded instructions include shifted-register EOR forms used by the profiled hot loop.

Important limitation: this parses disassembly text, not instruction bytes or QEMU TCG IR. It is a strict translator front-end prototype, not an authoritative guest decoder and not a QEMU dispatcher. The four-instruction stream is a controlled fixture corresponding to the guest assembly; it is not automatically extracted from the running QEMU process. Binary decode, instruction-byte verification, full register-state mapping, and QEMU handoff remain future gates.
