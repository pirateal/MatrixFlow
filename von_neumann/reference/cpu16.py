"""Independent instruction-level reference model for the MatrixFlow 16-bit CPU.

This model captures architectural state and instruction effects. It intentionally
does not model clock cycles, arbiter latency, fetch fusion, or physical timing.
The RTL remains synchronous and uses a single shared memory request channel.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

WORD_MASK = 0xFFFF
BYTE_MASK = 0xFF
REGISTER_COUNT = 8
MEMORY_WORDS = 256


@dataclass(frozen=True)
class StepResult:
    pc_before: int
    instruction: int | None
    pc_after: int
    retired: bool
    halted: bool
    zero_flag: bool
    debug_fault: bool
    debug_stack_fault: bool


@dataclass(frozen=True)
class RunResult:
    instructions: int
    halted: bool
    pc: int
    zero_flag: bool
    debug_fault: bool
    debug_stack_fault: bool


class CPU16:
    """Architectural reference for the documented 16-bit MatrixFlow ISA."""

    def __init__(
        self,
        memory: Sequence[int] | None = None,
        *,
        stack_top: int = 0xFF,
        stack_bottom: int = 0xE0,
    ) -> None:
        if not (0 <= stack_top <= BYTE_MASK and 0 <= stack_bottom <= BYTE_MASK):
            raise ValueError("stack bounds must be 8-bit addresses")
        if memory is None:
            self.memory = [0] * MEMORY_WORDS
        else:
            if len(memory) != MEMORY_WORDS:
                raise ValueError(f"memory must contain exactly {MEMORY_WORDS} words")
            self.memory = [int(value) & WORD_MASK for value in memory]

        self.stack_top = stack_top
        self.stack_bottom = stack_bottom
        self.stack_capacity = (
            stack_top - stack_bottom + 1 if stack_top >= stack_bottom else 0
        )
        self.reset()

    def reset(self, *, clear_memory: bool = False) -> None:
        """Reset architectural state; preserve memory unless explicitly cleared."""
        if clear_memory:
            self.memory = [0] * MEMORY_WORDS
        self.registers = [0] * REGISTER_COUNT
        self.pc = 0
        self.zero_flag = True
        self.stack_pointer = self.stack_top
        self.stack_depth = 0
        self.halted = False
        self.debug_fault = False
        self.debug_stack_fault = False

    def load_program(self, program: Iterable[int], *, start: int = 0) -> None:
        """Load 16-bit words into unified memory, wrapping addresses at 256."""
        if not (0 <= start <= BYTE_MASK):
            raise ValueError("program start must be an 8-bit address")
        for offset, instruction in enumerate(program):
            self.memory[(start + offset) & BYTE_MASK] = int(instruction) & WORD_MASK

    def _write_register(self, address: int, value: int) -> None:
        if address != 0:
            self.registers[address & 0x7] = value & WORD_MASK
        self.registers[0] = 0

    def step(self) -> StepResult:
        """Execute one architectural instruction, or return idle when halted."""
        pc_before = self.pc
        if self.halted:
            return StepResult(
                pc_before, None, self.pc, False, True, self.zero_flag,
                self.debug_fault, self.debug_stack_fault
            )

        instruction = self.memory[self.pc] & WORD_MASK
        opcode = (instruction >> 12) & 0xF
        rd = (instruction >> 9) & 0x7
        ra = (instruction >> 6) & 0x7
        rb = (instruction >> 3) & 0x7
        low_byte = instruction & BYTE_MASK
        sequential_pc = (self.pc + 1) & BYTE_MASK
        retired = True

        a = self.registers[ra]
        b = self.registers[rb]

        if opcode == 0x0:  # NOP
            self.pc = sequential_pc

        elif opcode == 0x1:  # LDI
            value = low_byte
            self._write_register(rd, value)
            self.zero_flag = value == 0
            self.pc = sequential_pc

        elif opcode == 0x2:  # ADD
            value = (a + b) & WORD_MASK
            self._write_register(rd, value)
            self.zero_flag = value == 0
            self.pc = sequential_pc

        elif opcode == 0x3:  # XOR
            value = a ^ b
            self._write_register(rd, value)
            self.zero_flag = value == 0
            self.pc = sequential_pc

        elif opcode == 0x4:  # AND
            value = a & b
            self._write_register(rd, value)
            self.zero_flag = value == 0
            self.pc = sequential_pc

        elif opcode == 0x5:  # OR
            value = a | b
            self._write_register(rd, value)
            self.zero_flag = value == 0
            self.pc = sequential_pc

        elif opcode == 0x6:  # direct LOAD
            value = self.memory[low_byte]
            self._write_register(rd, value)
            self.zero_flag = value == 0
            self.pc = sequential_pc

        elif opcode == 0x7:  # direct STORE
            self.memory[low_byte] = self.registers[rd] & WORD_MASK
            self.pc = sequential_pc

        elif opcode == 0x8:  # JMP
            self.pc = low_byte

        elif opcode == 0x9:  # JZ
            self.pc = low_byte if self.zero_flag else sequential_pc

        elif opcode == 0xA:  # register-indirect LOAD
            value = self.memory[self.registers[ra] & BYTE_MASK]
            self._write_register(rd, value)
            self.zero_flag = value == 0
            self.pc = sequential_pc

        elif opcode == 0xB:  # register-indirect STORE
            address = self.registers[ra] & BYTE_MASK
            self.memory[address] = self.registers[rd] & WORD_MASK
            self.pc = sequential_pc

        elif opcode == 0xC:  # CALL
            if self.stack_depth >= self.stack_capacity:
                self.debug_stack_fault = True
                self.halted = True
                retired = False
            else:
                self.memory[self.stack_pointer] = sequential_pc
                self.stack_pointer = (self.stack_pointer - 1) & BYTE_MASK
                self.stack_depth += 1
                self.pc = low_byte

        elif opcode == 0xD:  # RET
            if self.stack_depth == 0:
                self.debug_stack_fault = True
                self.halted = True
                retired = False
            else:
                return_address = (self.stack_pointer + 1) & BYTE_MASK
                self.pc = self.memory[return_address] & BYTE_MASK
                self.stack_pointer = return_address
                self.stack_depth -= 1

        elif opcode == 0xE:  # extended arithmetic
            subop = instruction & 0x7
            if subop > 3:
                self.debug_fault = True
                self.halted = True
                retired = False
            elif subop == 0:  # SUB
                value = (a - b) & WORD_MASK
                self._write_register(rd, value)
                self.zero_flag = value == 0
                self.pc = sequential_pc
            elif subop == 1:  # logical SHL
                value = (a << (b & 0xF)) & WORD_MASK
                self._write_register(rd, value)
                self.zero_flag = value == 0
                self.pc = sequential_pc
            elif subop == 2:  # logical SHR
                value = (a >> (b & 0xF)) & WORD_MASK
                self._write_register(rd, value)
                self.zero_flag = value == 0
                self.pc = sequential_pc
            else:  # CMP
                self.zero_flag = a == b
                self.pc = sequential_pc

        elif opcode == 0xF:  # HALT
            self.halted = True

        self.registers[0] = 0
        return StepResult(
            pc_before=pc_before,
            instruction=instruction,
            pc_after=self.pc,
            retired=retired,
            halted=self.halted,
            zero_flag=self.zero_flag,
            debug_fault=self.debug_fault,
            debug_stack_fault=self.debug_stack_fault,
        )

    def run(self, *, max_instructions: int = 10000) -> RunResult:
        """Run until HALT/fault, raising TimeoutError if the limit is exceeded."""
        if max_instructions < 0:
            raise ValueError("max_instructions must be non-negative")
        executed = 0
        while not self.halted and executed < max_instructions:
            self.step()
            executed += 1
        if not self.halted:
            raise TimeoutError(
                f"CPU16 did not halt within {max_instructions} instructions; pc=0x{self.pc:02X}"
            )
        return RunResult(
            instructions=executed,
            halted=self.halted,
            pc=self.pc,
            zero_flag=self.zero_flag,
            debug_fault=self.debug_fault,
            debug_stack_fault=self.debug_stack_fault,
        )


def encode_r(opcode: int, rd: int, ra: int, rb: int, *, low: int = 0) -> int:
    """Encode an R-format operation; low bits are normally zero."""
    return (
        ((opcode & 0xF) << 12)
        | ((rd & 0x7) << 9)
        | ((ra & 0x7) << 6)
        | ((rb & 0x7) << 3)
        | (low & 0x7)
    )


def encode_imm(opcode: int, rd: int, immediate: int) -> int:
    """Encode LDI or direct LOAD/STORE form."""
    return ((opcode & 0xF) << 12) | ((rd & 0x7) << 9) | (immediate & BYTE_MASK)


def encode_branch(opcode: int, target: int) -> int:
    """Encode JMP, JZ or CALL with an 8-bit absolute word address."""
    return ((opcode & 0xF) << 12) | (target & BYTE_MASK)


def encode_indirect(opcode: int, rd: int, ra: int) -> int:
    """Encode LOADR or STORER."""
    return ((opcode & 0xF) << 12) | ((rd & 0x7) << 9) | ((ra & 0x7) << 6)
