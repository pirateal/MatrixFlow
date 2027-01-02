# AArch64 guest instruction decoding boundary

Date: 2027-01-02
Branch: `matrixflow-native-kvm-vmm-v1`

`matrixflow_guest_decode.py` converts a deliberately small subset of Capstone-style AArch64 disassembly text into the typed operation records consumed by the guest-state prototype.

Supported forms:

- `mov` register-to-register and small immediate moves;
- non-flag-setting `add`, `sub`, `eor`, `and`, and `orr`, with register or immediate third operand;
- immediate `lsl`, `lsr`, and `asr`;
- `nop`.

The output explicitly records destination/source register indices, 32/64-bit width, immediate value, and whether the third operand is immediate. Register 31 aliases, SP, ZR, mismatched operand widths, flag-setting mnemonics, memory operations, branches, unsupported immediate forms, and unknown instructions are rejected.

The real-profile eligibility classifier now invokes this decoder for AArch64 TBs and attaches typed operations only for individually decoded instructions. A TB is eligible only if every instruction decodes; a partial decoded list never authorizes execution. The profile workflow still validates that the hottest mixed-effect TB stays on TCG.

Important limitation: this parses disassembly text, not instruction bytes or QEMU TCG IR. It is a strict translator front-end prototype, not an authoritative guest decoder and not a QEMU dispatcher. The C FP4 batch harness is still driven by explicit typed test streams. Binary decode, instruction-byte verification, state mapping, and QEMU handoff remain future gates.
