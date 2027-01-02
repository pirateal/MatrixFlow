#!/usr/bin/env python3
"""Apply the narrow QEMU 8.2.2 AArch64 MatrixFlow dispatch experiment."""
import argparse
import shutil
from pathlib import Path

def replace_once(path, old, new):
    text = path.read_text(encoding="utf-8")
    if new in text:
        return
    if old not in text:
        raise SystemExit(f"QEMU patch anchor missing in {path}: {old[:80]!r}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qemu-src", required=True)
    ap.add_argument("--matrixflow-root", required=True)
    ap.add_argument("--op-header", required=True)
    ap.add_argument("--dispatch-config", required=True)
    args = ap.parse_args()

    qemu = Path(args.qemu_src).resolve()
    root = Path(args.matrixflow_root).resolve()
    version = (qemu / "VERSION").read_text(encoding="utf-8").strip()
    if version != "8.2.2":
        raise SystemExit(f"expected QEMU 8.2.2, got {version}")

    dispatch_text = Path(args.dispatch_config).read_text(encoding="utf-8")
    if "\\n" in dispatch_text or len(dispatch_text.splitlines()) < 8:
        raise SystemExit("generated QEMU dispatch config is not a valid multiline C header")
    if "MF_QEMU_MATRIXFLOW_EXPECTED_WORD_COUNT 8" not in dispatch_text:
        raise SystemExit("dispatch config does not describe the verified eight-op prefix")

    mf_dir = root / "experiments/hypercloud/tcg_profile"
    shutil.copy2(args.op_header, mf_dir / "matrixflow_guest_decoded_stream.h")
    arm_tcg = qemu / "target/arm/tcg"
    shutil.copy2(args.dispatch_config,
                 arm_tcg / "matrixflow_qemu_dispatch_config.h")
    shutil.copy2(mf_dir / "matrixflow_qemu_helper.c",
                 arm_tcg / "matrixflow_qemu_helper.c")

    replace_once(qemu / "target/arm/helper.h",
                 '#ifdef TARGET_AARCH64\n#include "tcg/helper-a64.h"',
                 '#ifdef TARGET_AARCH64\nDEF_HELPER_1(matrixflow_a64_prefix, void, env)\n#include "tcg/helper-a64.h"')

    replace_once(arm_tcg / "meson.build",
                 "  'helper-a64.c',",
                 "  'helper-a64.c',\n  'matrixflow_qemu_helper.c',")

    translate = arm_tcg / "translate-a64.c"
    replace_once(translate,
                 '#include "cpregs.h"',
                 '#include "cpregs.h"\n#include "exec/helper-proto.h"\n#include "matrixflow_qemu_dispatch_config.h"')

    helper = """static bool matrixflow_a64_code_matches(DisasContext *s,
                                            CPUARMState *env,
                                            uint64_t pc,
                                            uint32_t first_insn)
{
    if (s->sctlr_b || MF_QEMU_MATRIXFLOW_EXPECTED_WORD_COUNT != 8) {
        return false;
    }
    for (unsigned i = 0; i < MF_QEMU_MATRIXFLOW_EXPECTED_WORD_COUNT; ++i) {
        uint32_t actual = i == 0 ? first_insn :
            arm_ldl_code(env, &s->base, pc + 4 * i, s->sctlr_b);
        if (actual != mf_qemu_matrixflow_expected_words[i]) {
            return false;
        }
    }
    return true;
}

"""
    replace_once(translate,
                 "static void aarch64_tr_translate_insn(DisasContextBase *dcbase, CPUState *cpu)",
                 helper + "static void aarch64_tr_translate_insn(DisasContextBase *dcbase, CPUState *cpu)")

    hook = """    if (!s->ss_active &&
        pc == MF_QEMU_MATRIXFLOW_START_PC &&
        matrixflow_a64_code_matches(s, env, pc, insn)) {
        gen_helper_matrixflow_a64_prefix(tcg_env);
        gen_a64_set_pc(s, tcg_constant_i64(MF_QEMU_MATRIXFLOW_RESUME_PC));
        s->pc_curr = MF_QEMU_MATRIXFLOW_RESUME_PC;
        s->base.pc_next = MF_QEMU_MATRIXFLOW_RESUME_PC;
        s->base.is_jmp = DISAS_JUMP;
        return;
    }

"""
    replace_once(translate,
                 "    s->insn = insn;\n    s->base.pc_next = pc + 4;\n",
                 "    s->insn = insn;\n    s->base.pc_next = pc + 4;\n\n" + hook)

    print("MATRIXFLOW_QEMU_PATCH_APPLIED version=8.2.2 guest_isa=aarch64 "
          "dispatch=byte-verified start=0x%x resume=0x%x" %
          (int(_macro(args.dispatch_config, "MF_QEMU_MATRIXFLOW_START_PC"), 0),
           int(_macro(args.dispatch_config, "MF_QEMU_MATRIXFLOW_RESUME_PC"), 0)))

def _macro(path, name):
    import re
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("#define " + name + " "):
            match = re.search(r"UINT64_C\((0x[0-9a-fA-F]+|[0-9]+)\)", line)
            if match:
                return match.group(1)
    raise SystemExit(f"missing generated dispatch macro: {name}")

if __name__ == "__main__":
    main()
