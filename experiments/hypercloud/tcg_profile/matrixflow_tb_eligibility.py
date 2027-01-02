#!/usr/bin/env python3
"""Conservative pre-dispatch classifier for QEMU plugin TB profile JSONL.

This is a policy/eligibility prototype only. It does not execute instructions,
translate operands, or hook QEMU. Unknown semantics always remain on QEMU TCG.
"""
import argparse
import json
import re
import sys
from matrixflow_guest_decode import decode_aarch64

# Only instructions whose architectural side effects are intentionally narrow.
# x86 arithmetic/logical instructions are excluded because they modify RFLAGS.
# AArch64 flag-setting forms (ADDS/SUBS/ANDS, etc.) are excluded.
PURE = {
    "x86_64": {"mov", "movabs", "nop"},
    "aarch64": {"mov", "add", "sub", "eor", "and", "orr",
                "lsl", "lsr", "asr", "nop"},
}

def parse_instruction(text):
    match = re.match(r"^\s*([a-zA-Z][a-zA-Z0-9.]*)\s*(.*?)\s*$", text)
    if not match:
        return None, ""
    return match.group(1).lower(), match.group(2).lower()

def classify_instruction(arch, text):
    if arch not in PURE:
        return False, "unknown-guest-isa"
    mnemonic, operands = parse_instruction(text)
    if mnemonic is None:
        return False, "unparseable-disassembly"
    if mnemonic not in PURE[arch]:
        return False, "unsupported-or-stateful-instruction"
    # Memory syntax and control-flow punctuation are never accepted here.
    if any(token in operands for token in ("[", "]", "(", ")", "!", ";")):
        return False, "memory-or-complex-addressing"
    if mnemonic == "nop" and operands:
        return False, "unexpected-nop-operands"
    if not operands and mnemonic != "nop":
        return False, "missing-operands"
    return True, "pure-register-or-immediate-candidate"

def classify_block(arch, row):
    instructions = row.get("instructions")
    if not isinstance(instructions, list) or not instructions:
        return {"eligible": False, "reason": "missing-instruction-list",
                "supported": [], "rejected": []}
    supported, rejected, typed_ops = [], [], []
    decoded_by_index = []
    for insn in instructions:
        text = insn.get("disasm", "") if isinstance(insn, dict) else ""
        if arch == "aarch64":
            decoded = decode_aarch64(text)
            ok = decoded is not None
            reason = ("decoded-to-typed-operation" if ok
                      else "unsupported-or-unmodelled-aarch64-form")
        else:
            decoded = None
            ok, reason = classify_instruction(arch, text)
        decoded_by_index.append(decoded if ok else None)
        if ok and decoded is not None:
            typed_ops.append(decoded)
        item = {"disasm": text, "reason": reason}
        (supported if ok else rejected).append(item)

    # A safe window is a contiguous run of fully decoded register-only ops.
    # It is only a candidate descriptor: no partial TB dispatch occurs here.
    safe_windows = []
    run_start = None
    for index in range(len(decoded_by_index) + 1):
        decoded = decoded_by_index[index] if index < len(decoded_by_index) else None
        if decoded is not None and run_start is None:
            run_start = index
        elif decoded is None and run_start is not None:
            run_end = index
            if run_end - run_start >= 2:
                safe_windows.append({
                    "start_index": run_start,
                    "end_index_exclusive": run_end,
                    "instruction_count": run_end - run_start,
                    "typed_ops": decoded_by_index[run_start:run_end],
                })
            run_start = None
    return {"eligible": not rejected, "reason":
            "all-instructions-within-conservative-subset" if not rejected
            else "one-or-more-instructions-require-tcg",
            "supported": supported, "rejected": rejected,
            "typed_ops": typed_ops if not rejected else [],
            "safe_windows": safe_windows}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=sorted(PURE), required=True)
    ap.add_argument("--profile", required=True)
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(args.profile, encoding="utf-8")
            if line.strip()]
    blocks = [row for row in rows if row.get("type") == "tb"]
    if not blocks:
        raise SystemExit("profile contains no translated blocks")
    results = []
    for row in blocks:
        result = classify_block(args.arch, row)
        results.append({"pc": row.get("pc"), "executions": row.get("executions", 0),
                        **result})
    eligible = sum(1 for row in results if row["eligible"])
    print(json.dumps({"type": "matrixflow_tb_eligibility", "schema": "v1",
                      "guest_isa": args.arch, "translated_blocks": len(results),
                      "eligible_blocks": eligible,
                      "tcg_fallback_blocks": len(results) - eligible,
                      "execution": "classification-only-no-dispatch",
                      "blocks": results}, sort_keys=True))
    return 0

if __name__ == "__main__":
    sys.exit(main())
