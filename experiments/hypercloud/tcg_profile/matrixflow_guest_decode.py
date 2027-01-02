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
    if mnemonic == "eor" and len(operands) == 4:
        dst, a, b = _reg(operands[0]), _reg(operands[1]), _reg(operands[2])
        shift_parts = operands[3].split()
        if (dst is None or a is None or b is None or
                dst[1] != a[1] or dst[1] != b[1] or len(shift_parts) != 2):
            return None
        shift_name = shift_parts[0]
        imm = _imm(shift_parts[1])
        shift_opcode = {"lsl": "EOR_LSL", "lsr": "EOR_LSR",
                        "asr": "EOR_ASR"}.get(shift_name)
        if shift_opcode is None or imm is None or imm < 0 or imm >= dst[1]:
            return None
        return {"opcode": shift_opcode, "dst": dst[0], "src_a": a[0],
                "src_b": b[0], "width": dst[1], "immediate": imm,
                "immediate_operand": False}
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

def main():
    import argparse
    import json
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True,
                    help="one Capstone-style AArch64 instruction per line")
    ap.add_argument("--output", required=True,
                    help="generated C header containing typed mf_guest_op records")
    args = ap.parse_args()
    instructions = [line.strip() for line in
                    Path(args.input).read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.lstrip().startswith("#")]
    decoded = [decode_aarch64(line) for line in instructions]
    if not decoded or any(item is None for item in decoded):
        bad = [line for line, item in zip(instructions, decoded) if item is None]
        raise SystemExit("unsupported AArch64 instruction(s): " + "; ".join(bad))
    opcodes = {"MOV": "MF_G_MOV", "MOVI": "MF_G_MOVI", "ADD": "MF_G_ADD",
               "SUB": "MF_G_SUB", "XOR": "MF_G_XOR", "AND": "MF_G_AND",
               "OR": "MF_G_OR", "SHL": "MF_G_SHL", "LSR": "MF_G_LSR",
               "ASR": "MF_G_ASR", "EOR_LSL": "MF_G_EOR_LSL",
               "EOR_LSR": "MF_G_EOR_LSR", "EOR_ASR": "MF_G_EOR_ASR",
               "NOP": "MF_G_NOP"}
    rows = []
    for op in decoded:
        rows.append("    {%s, %d, %d, %d, %d, UINT64_C(%d), %d}," % (
            opcodes[op["opcode"]], op["dst"], op["src_a"], op["src_b"],
            op["width"], op["immediate"], int(op["immediate_operand"])))
    header = ("/* Generated by matrixflow_guest_decode.py; do not edit. */\n"
              "#ifndef MATRIXFLOW_GUEST_DECODED_STREAM_H\n"
              "#define MATRIXFLOW_GUEST_DECODED_STREAM_H\n"
              "static const mf_guest_op mf_decoded_guest_ops[] = {\n" +
              "\n".join(rows) + "\n};\n"
              "#define MF_DECODED_GUEST_OP_COUNT "
              "(sizeof(mf_decoded_guest_ops) / sizeof(mf_decoded_guest_ops[0]))\n"
              "#define MF_DECODED_GUEST_TB_PC UINT64_C(0)\n"
              "#define MF_DECODED_GUEST_START_PC UINT64_C(0)\n"
              "#define MF_DECODED_GUEST_RESUME_PC UINT64_C(0)\n"
              "#endif\n")
    Path(args.output).write_text(header, encoding="utf-8")
    print("MATRIXFLOW_GUEST_DECODE_PASS instructions=%d output=%s" %
          (len(decoded), args.output))

if __name__ == "__main__":
    main()
