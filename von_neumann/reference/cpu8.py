"""Tiny 8-bit stored-program CPU: architectural golden model.

Instruction format: opcode in high nibble, operand in low nibble.
Instructions with an immediate/address byte consume the following byte.
Program and data share the same 256-byte memory.
"""
from dataclasses import dataclass, field

MASK = 0xFF

@dataclass
class CPU8:
    memory: bytearray = field(default_factory=lambda: bytearray(256))
    a: int = 0
    b: int = 0
    pc: int = 0
    ir: int = 0
    zero: bool = False
    carry: bool = False
    negative: bool = False
    overflow: bool = False
    halted: bool = False
    instructions: int = 0

    def load(self, program: bytes, address: int = 0) -> None:
        if address < 0 or address + len(program) > 256:
            raise ValueError("program does not fit in 256-byte memory")
        self.memory[address:address + len(program)] = program
        self.pc = address & MASK

    def _fetch(self) -> int:
        value = self.memory[self.pc]
        self.pc = (self.pc + 1) & MASK
        return value

    def _fetch_operand(self) -> int:
        return self._fetch()

    def _set_nz(self, value: int) -> None:
        value &= MASK
        self.zero = value == 0
        self.negative = bool(value & 0x80)

    def step(self) -> dict:
        if self.halted:
            return self.snapshot()
        start_pc = self.pc
        self.ir = self._fetch()
        opcode = self.ir >> 4
        operand = self.ir & 0x0F

        if opcode == 0x0:  # NOP
            pass
        elif opcode == 0x1:  # LDI A, immediate
            self.a = self._fetch_operand()
            self._set_nz(self.a)
        elif opcode == 0x2:  # LDI B, immediate
            self.b = self._fetch_operand()
            self._set_nz(self.b)
        elif opcode == 0x3:  # LOAD A, [absolute address]
            self.a = self.memory[self._fetch_operand()]
            self._set_nz(self.a)
        elif opcode == 0x4:  # STORE A, [absolute address]
            self.memory[self._fetch_operand()] = self.a
        elif opcode == 0x5:  # ADD A, B
            total = self.a + self.b
            result = total & MASK
            self.carry = total > MASK
            self.overflow = bool((~(self.a ^ self.b) & (self.a ^ result) & 0x80))
            self.a = result
            self._set_nz(self.a)
        elif opcode == 0x6:  # XOR A, B
            self.a = (self.a ^ self.b) & MASK
            self.carry = False
            self.overflow = False
            self._set_nz(self.a)
        elif opcode == 0x7:  # JMP absolute
            self.pc = self._fetch_operand()
        elif opcode == 0x8:  # JZ absolute
            target = self._fetch_operand()
            if self.zero:
                self.pc = target
        elif opcode == 0xF:  # HALT
            self.halted = True
        else:
            raise ValueError(f"illegal opcode 0x{opcode:X} at 0x{start_pc:02X}")

        self.instructions += 1
        return self.snapshot()

    def run(self, max_instructions: int = 10000) -> list[dict]:
        trace = []
        while not self.halted:
            if len(trace) >= max_instructions:
                raise RuntimeError("instruction limit reached before HALT")
            trace.append(self.step())
        return trace

    def snapshot(self) -> dict:
        return {
            "pc": self.pc, "ir": self.ir, "a": self.a, "b": self.b,
            "zero": self.zero, "carry": self.carry,
            "negative": self.negative, "overflow": self.overflow,
            "halted": self.halted, "instructions": self.instructions,
        }
