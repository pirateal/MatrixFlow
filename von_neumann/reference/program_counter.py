"""8-bit program-counter reference models: word and MatrixFlow bit-plane layouts."""

class ProgramCounterReference:
    def __init__(self): self.value = 0
    def step(self, *, reset=False, load=False, load_value=0, enable=False):
        if not 0 <= load_value <= 0xFF: raise ValueError("load_value must be an unsigned 8-bit value")
        if reset: self.value = 0
        elif load: self.value = load_value
        elif enable: self.value = (self.value + 1) & 0xFF
        return self.value

class MatrixFlowProgramCounter:
    """Same state machine, storing each bit in an independent 1-bit plane."""
    def __init__(self): self.planes = [0] * 8
    def read(self): return sum((bit & 1) << index for index, bit in enumerate(self.planes))
    def step(self, *, reset=False, load=False, load_value=0, enable=False):
        if not 0 <= load_value <= 0xFF: raise ValueError("load_value must be an unsigned 8-bit value")
        if reset: value = 0
        elif load: value = load_value
        elif enable: value = (self.read() + 1) & 0xFF
        else: value = self.read()
        self.planes = [(value >> index) & 1 for index in range(8)]
        return self.read()
