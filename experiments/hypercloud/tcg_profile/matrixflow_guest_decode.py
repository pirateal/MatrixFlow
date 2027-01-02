#!/usr/bin/env python3
"""Strict AArch64 disassembly-to-typed-op decoder for the MatrixFlow prototype.

This is a small decoder for Capstone-style text, not an instruction decoder for
binary opcodes. Unknown syntax and special registers fail closed.
"""
import re

REG = re.compile(r"^([xw])(30|[12]?[0-9])$", re.IGNORECASE)
IMM = re.compile(r"^#(-?(?:0x[0-9a-f]+|[0-9]+))$", re.IGNORECASE)
BINARY = {"add": "ADD", "sub": "SUB", "eor": "XOR",
          "and": "AND", "orr": "OR"}
SHIFTS = {"lsl": "SHL", "lsr": "LSR", "asr": "ASR"}

def _reg(token):
    m = REG.fullmatch(token.strip())
    if not m:
        return None
    width = 64 if m.group(1).lower() == "x" else 32
    index = int(m.group(2))
    if index > 30:
        return None
    return index, width

def _imm(token):
    m = IMM.fullmatch(token.strip())
    if not m:
        return None
    try:
        return int(m.group(1), 0)
    except ValueError:
        return None

def decode_aarch64(text):
    if not isinstance(text, str):
        return None
    text = text.strip().lower()
    if not text:
        return None
    parts = text.split(None, 1)
    mnemonic = parts[0]
    operands = [x.strip() for x in parts[1].split(",")] if len(parts) == 2 else []
    if mnemonic == "nop" and not operands:
        return {"opcode": "NOP", "dst": 0, "src_a": 0, "src_b": 0,
                "width": 64, "immediate": 0, "immediate_operand": False}
    if mnemonic == "mov" and len(operands) == 2:
        dst, src = _reg(operands[0]), _reg(operands[1])
        if dst is None:
            return None
        if src is not None and src[1] == dst[1]:
            return {"opcode": "MOV", "dst": dst[0], "src_a": src[0],
                    "src_b": 0, "width": dst[1], "immediate": 0,
                    "immediate_operand": False}
        imm = _imm(operands[1])
        if imm is not None and 0 <= imm <= 0xffffffff:
            return {"opcode": "MOVI", "dst": dst[0], "src_a": 0,
                    "src_b": 0, "width": dst[1], "immediate": imm,
                    "immediate_operand": False}
        return None
    if mnemonic in BINARY and len(operands) == 3:
        dst, a = _reg(operands[0]), _reg(operands[1])
        if dst is None or a is None or dst[1] != a[1]:
            return None
        b = _reg(operands[2])
        if b is not None and b[1] == dst[1]:
            return {"opcode": BINARY[mnemonic], "dst": dst[0],
                    "src_a": a[0], "src_b": b[0], "width": dst[1],
                    "immediate": 0, "immediate_operand": False}
        imm = _imm(operands[2])
        if imm is not None and 0 <= imm < (1 << dst[1]):
            return {"opcode": BINARY[mnemonic], "dst": dst[0],
                    "src_a": a[0], "src_b": 0, "width": dst[1],
                    "immediate": imm, "immediate_operand": True}
        return None
    if mnemonic in SHIFTS and len(operands) == 3:
        dst, a = _reg(operands[0]), _reg(operands[1])
        imm = _imm(operands[2])
        if (dst is None or a is None or dst[1] != a[1] or
                imm is None or imm < 0 or imm >= dst[1]):
            return None
        return {"opcode": SHIFTS[mnemonic], "dst": dst[0],
                "src_a": a[0], "src_b": 0, "width": dst[1],
                "immediate": imm, "immediate_operand": False}
    return None
