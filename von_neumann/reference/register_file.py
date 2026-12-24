"""8x8 two-read/one-write register-file reference models.

Register zero is hardwired to zero. Writes commit on an explicit step edge.
The MatrixFlow model stores the same state transposed into eight bit-planes:
plane[bit][register]. This is a representation experiment, not a claim of
reduced flip-flop count or physical area.
"""
from dataclasses import dataclass, field

MASK = 0xFF
REG_COUNT = 8


@dataclass
class RegisterFileReference:
    registers: list[int] = field(default_factory=lambda: [0] * REG_COUNT)

    def read(self, address: int) -> int:
        if not 0 <= address < REG_COUNT:
            raise ValueError("register address must be in range 0..7")
        return 0 if address == 0 else self.registers[address] & MASK

    def step(self, *, reset: bool = False, write_enable: bool = False,
             write_address: int = 0, write_data: int = 0) -> None:
        if not 0 <= write_address < REG_COUNT:
            raise ValueError("register address must be in range 0..7")
        if reset:
            self.registers = [0] * REG_COUNT
        elif write_enable and write_address != 0:
            self.registers[write_address] = write_data & MASK
        self.registers[0] = 0


@dataclass
class MatrixFlowRegisterLattice:
    """Bit-sliced state: eight 8-bit planes, one bit per register per plane."""
    planes: list[int] = field(default_factory=lambda: [0] * 8)

    def read(self, address: int) -> int:
        if not 0 <= address < REG_COUNT:
            raise ValueError("register address must be in range 0..7")
        if address == 0:
            return 0
        value = 0
        for bit, plane in enumerate(self.planes):
            value |= ((plane >> address) & 1) << bit
        return value

    def step(self, *, reset: bool = False, write_enable: bool = False,
             write_address: int = 0, write_data: int = 0) -> None:
        if not 0 <= write_address < REG_COUNT:
            raise ValueError("register address must be in range 0..7")
        if reset:
            self.planes = [0] * 8
        elif write_enable and write_address != 0:
            mask = 1 << write_address
            data = write_data & MASK
            for bit in range(8):
                if (data >> bit) & 1:
                    self.planes[bit] |= mask
                else:
                    self.planes[bit] &= ~mask
        # Register zero's column is structurally forced to zero.
        for bit in range(8):
            self.planes[bit] &= 0xFE

    def decode_registers(self) -> list[int]:
        return [self.read(address) for address in range(REG_COUNT)]
