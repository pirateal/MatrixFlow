import unittest
from matrixflow_tb_eligibility import classify_block, classify_instruction

class EligibilityTests(unittest.TestCase):
    def test_x86_register_moves_are_candidates(self):
        row = {"instructions": [{"disasm": "mov rax, rbx"},
                                {"disasm": "movabs rcx, 0x10"},
                                {"disasm": "nop"}]}
        self.assertTrue(classify_block("x86_64", row)["eligible"])

    def test_aarch64_non_flag_setting_integer_block(self):
        row = {"instructions": [{"disasm": "eor x0, x0, x1"},
                                {"disasm": "add x2, x2, #17"},
                                {"disasm": "lsl x3, x3, #13"}]}
        self.assertTrue(classify_block("aarch64", row)["eligible"])

    def test_memory_access_forces_tcg(self):
        for arch, insn in [("x86_64", "mov rax, qword ptr [rbx]"),
                           ("aarch64", "ldr x0, [x1]")]:
            result = classify_block(arch, {"instructions": [{"disasm": insn}]})
            self.assertFalse(result["eligible"])

    def test_control_flow_and_flag_setting_force_tcg(self):
        for arch, insn in [("x86_64", "jne 0x401000"),
                           ("x86_64", "xor rax, rbx"),
                           ("aarch64", "adds x0, x1, x2"),
                           ("aarch64", "b.ne 0x400100")]:
            self.assertFalse(classify_instruction(arch, insn)[0])

    def test_unknown_or_empty_metadata_fails_closed(self):
        self.assertFalse(classify_block("mips", {"instructions": [{"disasm": "add $1,$2,$3"}]})["eligible"])
        self.assertFalse(classify_block("x86_64", {"instructions": []})["eligible"])
        self.assertFalse(classify_instruction("x86_64", "")[0])

if __name__ == "__main__":
    unittest.main(verbosity=2)
