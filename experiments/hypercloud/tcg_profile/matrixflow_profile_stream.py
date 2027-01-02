#!/usr/bin/env python3
"""Extract a fully decoded pure-op window from a live QEMU TB profile."""
import argparse
import json
from pathlib import Path

from matrixflow_tb_eligibility import classify_block

EXPECTED_PREFIX = [
    "eor x0, x0, x0, lsl #13",
    "eor x0, x0, x0, lsr #7",
    "and x6, x0, #0xff",
    "and w1, w0, #0xff",
    "add w1, w1, #0x11",
    "eor x0, x0, x0, lsl #17",
    "eor x3, x0, x2",
    "and x1, x1, #0xff",
]

OPCODES = {
    "MOV": "MF_G_MOV", "MOVI": "MF_G_MOVI", "ADD": "MF_G_ADD",
    "SUB": "MF_G_SUB", "XOR": "MF_G_XOR", "AND": "MF_G_AND",
    "OR": "MF_G_OR", "SHL": "MF_G_SHL", "LSR": "MF_G_LSR",
    "ASR": "MF_G_ASR", "EOR_LSL": "MF_G_EOR_LSL",
    "EOR_LSR": "MF_G_EOR_LSR", "EOR_ASR": "MF_G_EOR_ASR",
    "NOP": "MF_G_NOP",
}

def extract(profile_path, output_path, minimum=8, limit=8, dispatch_config_path=None):
    rows = [json.loads(line) for line in
            Path(profile_path).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    blocks = [row for row in rows if row.get("type") == "tb"]
    candidates = []
    for row in blocks:
        result = classify_block("aarch64", row)
        disasm = [item.get("disasm", "").strip().lower()
                  for item in row.get("instructions", [])]
        for window in result.get("safe_windows", []):
            if window["instruction_count"] < minimum:
                continue
            start = window["start_index"]
            segment = disasm[start:start + window["instruction_count"]]
            for offset in range(0, len(segment) - len(EXPECTED_PREFIX) + 1):
                if segment[offset:offset + len(EXPECTED_PREFIX)] == EXPECTED_PREFIX:
                    op_offset = offset
                    ops = window["typed_ops"][op_offset:op_offset + limit]
                    candidates.append((len(ops), row.get("executions", 0),
                                       row, start + offset, ops, window))
    if not candidates:
        raise SystemExit(f"no AArch64 TB with the expected pure-op prefix of at least {minimum} ops")
    candidates.sort(key=lambda x: (x[1], x[0]), reverse=True)
    count, executions, row, start_index, ops, window = candidates[0]
    insns = row.get("instructions", [])
    def pc_value(value):
        return int(value, 0) if isinstance(value, str) else int(value)
    tb_pc = pc_value(row.get("pc", 0))
    start_pc = pc_value(insns[start_index].get("pc", tb_pc))
    resume_index = start_index + len(ops)
    resume_pc = (pc_value(insns[resume_index].get("pc"))
                 if resume_index < len(insns) else start_pc + 4 * len(ops))
    insn_bytes = []
    for instruction in insns[start_index:start_index + len(ops)]:
        raw = instruction.get("bytes", "")
        try:
            value = bytes.fromhex(raw)
        except ValueError:
            raise SystemExit("invalid instruction byte metadata in live QEMU profile")
        if len(value) != 4:
            raise SystemExit("AArch64 dispatch requires exactly 4 bytes per instruction")
        insn_bytes.append(int.from_bytes(value, "little"))
    lines = []
    for op in ops:
        lines.append("    {%s, %d, %d, %d, %d, UINT64_C(%d), %d}," % (
            OPCODES[op["opcode"]], op["dst"], op["src_a"], op["src_b"],
            op["width"], op["immediate"], int(op["immediate_operand"])))
    header = ("/* Generated from a live QEMU plugin profile; do not edit. */\n"
              "#ifndef MATRIXFLOW_GUEST_DECODED_STREAM_H\n"
              "#define MATRIXFLOW_GUEST_DECODED_STREAM_H\n"
              "static const mf_guest_op mf_decoded_guest_ops[] = {\n" +
              "\n".join(lines) + "\n};\n"
              "#define MF_DECODED_GUEST_OP_COUNT "
              "(sizeof(mf_decoded_guest_ops) / sizeof(mf_decoded_guest_ops[0]))\n"
              "#define MF_DECODED_GUEST_TB_PC UINT64_C(%d)\n"
              "#define MF_DECODED_GUEST_START_PC UINT64_C(%d)\n"
              "#define MF_DECODED_GUEST_RESUME_PC UINT64_C(%d)\n"
              "#endif\n") % (tb_pc, start_pc, resume_pc)
    Path(output_path).write_text(header, encoding="utf-8")
    if dispatch_config_path:
        words = ", ".join("UINT32_C(0x%08x)" % word for word in insn_bytes)
        config = ("/* Generated from live QEMU guest instruction bytes. */\\n"
                  "#ifndef MATRIXFLOW_QEMU_DISPATCH_CONFIG_H\\n"
                  "#define MATRIXFLOW_QEMU_DISPATCH_CONFIG_H\\n"
                  "#define MF_QEMU_MATRIXFLOW_TB_PC UINT64_C(0x%x)\\n"
                  "#define MF_QEMU_MATRIXFLOW_START_PC UINT64_C(0x%x)\\n"
                  "#define MF_QEMU_MATRIXFLOW_RESUME_PC UINT64_C(0x%x)\\n"
                  "#define MF_QEMU_MATRIXFLOW_EXPECTED_WORD_COUNT %d\\n"
                  "static const uint32_t mf_qemu_matrixflow_expected_words[] = {%s};\\n"
                  "#endif\\n") % (tb_pc, start_pc, resume_pc, len(insn_bytes), words)
        Path(dispatch_config_path).write_text(config, encoding="utf-8")
    print("MATRIXFLOW_PROFILE_STREAM_PASS tb_pc=0x%x start_pc=0x%x resume_pc=0x%x executions=%d instructions=%d window=%d" %
          (tb_pc, start_pc, resume_pc, executions, len(ops), count))
    return row, {"start_index": start_index, "instruction_count": len(ops),
                 "typed_ops": ops, "source_window": window}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--minimum", type=int, default=8)
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--dispatch-config")
    args = ap.parse_args()
    extract(args.profile, args.output, args.minimum, args.limit,
            args.dispatch_config)

if __name__ == "__main__":
    main()
