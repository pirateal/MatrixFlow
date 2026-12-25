import unittest

from cpu16 import CPU16, encode_branch, encode_imm, encode_indirect, encode_r


class CPU16ReferenceTests(unittest.TestCase):
    def cpu(self, program, **kwargs):
        machine = CPU16(**kwargs)
        machine.load_program(program)
        return machine

    def test_ldi_r0_and_wrapping_add(self):
        machine = CPU16()
        machine.registers[1] = 0xFFFF
        machine.registers[2] = 1
        machine.load_program([
            encode_r(0x2, 3, 1, 2),
            encode_r(0x2, 0, 1, 2),
            0xF000,
        ])
        machine.run()
        self.assertEqual(machine.registers[3], 0)
        self.assertEqual(machine.registers[0], 0)
        self.assertTrue(machine.zero_flag)

    def test_boolean_operations_and_zero_flag(self):
        machine = self.cpu([
            encode_imm(0x1, 1, 0xA5),
            encode_imm(0x1, 2, 0x3C),
            encode_r(0x3, 3, 1, 2),
            encode_r(0x4, 4, 1, 2),
            encode_r(0x5, 5, 1, 2),
            0xF000,
        ])
        machine.run()
        self.assertEqual(machine.registers[3], 0x99)
        self.assertEqual(machine.registers[4], 0x24)
        self.assertEqual(machine.registers[5], 0xBD)
        self.assertFalse(machine.zero_flag)

    def test_direct_load_store(self):
        machine = self.cpu([
            encode_imm(0x1, 1, 0x5A),
            encode_imm(0x7, 1, 0x80),
            encode_imm(0x6, 2, 0x80),
            0xF000,
        ])
        machine.run()
        self.assertEqual(machine.memory[0x80], 0x5A)
        self.assertEqual(machine.registers[2], 0x5A)
        self.assertFalse(machine.zero_flag)

    def test_register_indirect_load_store(self):
        machine = self.cpu([
            encode_imm(0x1, 1, 0xA5),  # data
            encode_imm(0x1, 2, 0x90),  # address
            encode_indirect(0xB, 1, 2),
            encode_indirect(0xA, 3, 2),
            0xF000,
        ])
        machine.run()
        self.assertEqual(machine.memory[0x90], 0xA5)
        self.assertEqual(machine.registers[3], 0xA5)

    def test_jmp_and_jz_taken_and_not_taken(self):
        machine = self.cpu([
            encode_imm(0x1, 1, 0),
            encode_branch(0x9, 4),  # zero flag set
            encode_imm(0x1, 1, 0xEE),  # skipped
            encode_branch(0x8, 5),
            encode_imm(0x1, 1, 0x11),
            encode_branch(0x9, 7),  # zero flag false
            encode_imm(0x1, 2, 0x22),
            0xF000,
        ])
        machine.run()
        self.assertEqual(machine.registers[1], 0x11)
        self.assertEqual(machine.registers[2], 0x22)

    def test_extended_sub_shifts_and_compare(self):
        machine = CPU16()
        machine.registers[1] = 0x0003
        machine.registers[2] = 1
        machine.load_program([
            encode_r(0xE, 3, 1, 2, low=0),  # SUB
            encode_r(0xE, 4, 1, 2, low=1),  # SHL
            encode_r(0xE, 5, 1, 2, low=2),  # SHR
            encode_r(0xE, 7, 1, 1, low=3),  # CMP equal; rd ignored
            0xF000,
        ])
        machine.run()
        self.assertEqual(machine.registers[3], 2)
        self.assertEqual(machine.registers[4], 6)
        self.assertEqual(machine.registers[5], 1)
        self.assertTrue(machine.zero_flag)
        self.assertEqual(machine.registers[7], 0)

    def test_extended_invalid_subopcode_faults_and_halts(self):
        machine = self.cpu([encode_r(0xE, 1, 2, 3, low=4)])
        result = machine.step()
        self.assertTrue(machine.halted)
        self.assertTrue(machine.debug_fault)
        self.assertFalse(result.retired)
        self.assertEqual(machine.pc, 0)

    def test_reserved_r_type_low_bits_are_dont_care_in_current_rtl(self):
        machine = CPU16()
        machine.registers[1] = 7
        machine.registers[2] = 9
        machine.load_program([encode_r(0x2, 3, 1, 2, low=7), 0xF000])
        machine.run()
        self.assertEqual(machine.registers[3], 16)
        self.assertFalse(machine.debug_fault)

    def test_nested_call_ret_pushes_sequential_return_addresses(self):
        machine = self.cpu([
            encode_branch(0xC, 4),   # CALL 4, saves 1 at FF
            0xF000,                  # return to HALT
            0x0000,
            0x0000,
            encode_branch(0xC, 8),   # CALL 8, saves 5 at FE
            encode_r(0xD, 0, 0, 0),  # RET
            0x0000,
            0x0000,
            encode_imm(0x1, 1, 0x42),
            encode_r(0xD, 0, 0, 0),
        ])
        machine.run()
        self.assertEqual(machine.memory[0xFF], 1)
        self.assertEqual(machine.memory[0xFE], 5)
        self.assertEqual(machine.registers[1], 0x42)
        self.assertEqual(machine.stack_pointer, 0xFF)
        self.assertEqual(machine.stack_depth, 0)
        self.assertFalse(machine.debug_stack_fault)

    def test_empty_stack_ret_faults_without_memory_access(self):
        machine = self.cpu([0xD000])
        before = list(machine.memory)
        result = machine.step()
        self.assertTrue(machine.halted)
        self.assertTrue(machine.debug_stack_fault)
        self.assertFalse(result.retired)
        self.assertEqual(machine.memory, before)
        self.assertEqual(machine.stack_pointer, 0xFF)

    def test_full_stack_call_faults_without_out_of_bounds_write(self):
        machine = self.cpu(
            [encode_branch(0xC, 0)],
            stack_top=0xFF,
            stack_bottom=0xFE,
        )
        machine.step()
        machine.step()
        self.assertEqual(machine.stack_depth, 2)
        self.assertEqual(machine.stack_pointer, 0xFD)
        self.assertEqual(machine.memory[0xFF], 1)
        self.assertEqual(machine.memory[0xFE], 1)
        before = machine.memory[0xFD]
        result = machine.step()
        self.assertTrue(machine.halted)
        self.assertTrue(machine.debug_stack_fault)
        self.assertFalse(result.retired)
        self.assertEqual(machine.memory[0xFD], before)

    def test_fault_outputs_are_sticky_until_reset(self):
        machine = self.cpu([0xE004])
        machine.step()
        self.assertTrue(machine.debug_fault)
        machine.reset()
        self.assertFalse(machine.debug_fault)
        self.assertFalse(machine.debug_stack_fault)
        self.assertEqual(machine.memory[0], 0xE004)

    def test_reset_preserves_memory_and_restores_architectural_state(self):
        machine = CPU16()
        machine.registers[1] = 123
        machine.pc = 7
        machine.zero_flag = False
        machine.memory[7] = 0xF000
        machine.reset()
        self.assertEqual(machine.pc, 0)
        self.assertEqual(machine.registers, [0] * 8)
        self.assertTrue(machine.zero_flag)
        self.assertEqual(machine.memory[7], 0xF000)

    def test_constructor_and_program_validation(self):
        with self.assertRaises(ValueError):
            CPU16(memory=[0] * 255)
        machine = CPU16()
        with self.assertRaises(ValueError):
            machine.load_program([0], start=256)


if __name__ == "__main__":
    unittest.main()
