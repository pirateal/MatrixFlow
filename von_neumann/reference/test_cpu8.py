import unittest
from cpu8 import CPU8

class CPU8Tests(unittest.TestCase):
    def test_immediate_add_and_store(self):
        # LDI A, 250; LDI B, 10; ADD A,B; STORE A,[0xF0]; HALT
        cpu = CPU8()
        cpu.load(bytes([0x10, 250, 0x20, 10, 0x50, 0x40, 0xF0, 0xF0]))
        cpu.run()
        self.assertEqual(cpu.a, 4)
        self.assertTrue(cpu.carry)
        self.assertEqual(cpu.memory[0xF0], 4)
        self.assertTrue(cpu.halted)

    def test_xor_and_zero_flag(self):
        cpu = CPU8()
        cpu.load(bytes([0x10, 0xA5, 0x20, 0xA5, 0x60, 0xF0]))
        cpu.run()
        self.assertEqual(cpu.a, 0)
        self.assertTrue(cpu.zero)

    def test_taken_and_untaken_jz(self):
        cpu = CPU8()
        # A=0 sets Z; JZ jumps to HALT at byte 6, skipping LDI A,7.
        cpu.load(bytes([0x10, 0, 0x80, 6, 0x10, 7, 0xF0]))
        cpu.run()
        self.assertEqual(cpu.a, 0)
        self.assertEqual(cpu.pc, 7)

        cpu = CPU8()
        # A=1 clears Z; JZ falls through and loads A=7.
        cpu.load(bytes([0x10, 1, 0x80, 6, 0x10, 7, 0xF0]))
        cpu.run()
        self.assertEqual(cpu.a, 7)

    def test_program_and_data_share_memory(self):
        cpu = CPU8()
        cpu.load(bytes([0x10, 0x42, 0x40, 0x20, 0xF0]))
        cpu.run()
        self.assertEqual(cpu.memory[0x20], 0x42)
        self.assertEqual(cpu.memory[0], 0x10)  # program remains in same memory

    def test_instruction_limit(self):
        cpu = CPU8()
        cpu.load(bytes([0x70, 0x00]))  # JMP 0
        with self.assertRaises(RuntimeError):
            cpu.run(max_instructions=5)

    def test_invalid_opcode(self):
        cpu = CPU8()
        cpu.load(bytes([0x90]))
        with self.assertRaises(ValueError):
            cpu.step()

if __name__ == "__main__":
    unittest.main()
