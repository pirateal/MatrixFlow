"""FP4 digital circuit primitives and stateful blocks."""
from .core import Component, fp4

# Each two-input gate is a 16 x 16 truth table over FP4 bit-vectors.
GATE_LUTS = {
    "and": tuple(tuple(a & b for b in range(16)) for a in range(16)),
    "or": tuple(tuple(a | b for b in range(16)) for a in range(16)),
    "xor": tuple(tuple(a ^ b for b in range(16)) for a in range(16)),
    "nand": tuple(tuple((~(a & b)) & 15 for b in range(16)) for a in range(16)),
    "nor": tuple(tuple((~(a | b)) & 15 for b in range(16)) for a in range(16)),
}
class Gate2(Component):
    def __init__(self, name: str, operation: str):
        if operation not in GATE_LUTS: raise ValueError(operation)
        super().__init__(name, {"a": 0, "b": 0}, {"y": 0})
        self.operation = operation
    def evaluate(self, pins):
        return {"y": GATE_LUTS[self.operation][pins["a"]][pins["b"]]}

class Inverter(Component):
    def __init__(self, name):
        super().__init__(name, {"a": 0}, {"y": 15})
    def evaluate(self, pins): return {"y": (~pins["a"]) & 15}

class Mux2(Component):
    def __init__(self, name):
        super().__init__(name, {"select": 0, "a": 0, "b": 0}, {"y": 0})
    def evaluate(self, p): return {"y": p["b"] if p["select"] & 1 else p["a"]}

class Adder4(Component):
    def __init__(self, name):
        super().__init__(name, {"a": 0, "b": 0, "carry_in": 0},
                         {"sum": 0, "carry_out": 0})
    def evaluate(self, p):
        total = p["a"] + p["b"] + (p["carry_in"] & 1)
        return {"sum": total & 15, "carry_out": (total >> 4) & 1}

class InputPort(Component):
    sequential = True
    def __init__(self, name, initial=0):
        super().__init__(name, {}, {"out": fp4(initial)})
    def set(self, value): self.outputs["out"] = fp4(value)

class Register4(Component):
    sequential = True
    def __init__(self, name, initial=0):
        super().__init__(name, {"data": 0, "enable": 0}, {"q": fp4(initial)})
    def tick(self, p):
        if p["enable"] & 1: self.outputs["q"] = p["data"]

class Counter4(Component):
    sequential = True
    def __init__(self, name, initial=0):
        super().__init__(name, {"clock": 0, "enable": 1, "reset": 0},
                         {"q": fp4(initial)})
        self._previous_clock = 0
    def tick(self, p):
        clock = p["clock"] & 1
        if p["reset"] & 1:
            self.outputs["q"] = 0
        elif (p["enable"] & 1) and clock and not self._previous_clock:
            self.outputs["q"] = (self.outputs["q"] + 1) & 15
        self._previous_clock = clock

class HexDecoder(Component):
    SEGMENTS = (0x3F,0x06,0x5B,0x4F,0x66,0x6D,0x7D,0x07,
                0x7F,0x6F,0x77,0x7C,0x39,0x5E,0x79,0x71)
    def __init__(self, name):
        super().__init__(name, {"nibble": 0}, {"segments_lo": 0, "segments_hi": 0})
    def evaluate(self, p):
        word = self.SEGMENTS[p["nibble"]]
        return {"segments_lo": word & 15, "segments_hi": (word >> 4) & 7}
