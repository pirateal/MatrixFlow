#!/usr/bin/env python3
"""MF-02: interconnected digital and quantized-analog circuit experiments.

Runner validation revision.

FP4 is used as a 0..15 signal/state alphabet. This is a software circuit
simulator, not a claim of transistor-level or physical IC equivalence.
"""
from __future__ import annotations
from dataclasses import dataclass
import time

MASK = 0xF

# ---- Digital primitive library: each signal is a 4-bit FP4 word. ----
def inv(a): return (~a) & MASK
def and4(a, b): return (a & b) & MASK
def or4(a, b): return (a | b) & MASK
def xor4(a, b): return (a ^ b) & MASK
def mux4(sel, a, b): return (b if sel & 1 else a) & MASK

def half_adder(a, b):
    return ((a ^ b) & 1, (a & b) & 1)

def full_adder(a, b, carry):
    s = (a ^ b ^ carry) & 1
    c = ((a & b) | (a & carry) | (b & carry)) & 1
    return s, c

def ripple_add4(a, b, carry=0):
    result, c = 0, carry & 1
    for bit in range(4):
        s, c = full_adder((a >> bit) & 1, (b >> bit) & 1, c)
        result |= s << bit
    return result & MASK, c

# ---- Module interfaces: named ports connect independent circuits. ----
@dataclass
class Bus:
    value: int = 0
    def write(self, value): self.value = value & MASK
    def read(self): return self.value

class FourBitCounter:
    def __init__(self): self.q = 0
    def clock(self, edge):
        if edge: self.q = (self.q + 1) & MASK
        return self.q

SEGMENTS = {
    0: 0b0111111, 1: 0b0000110, 2: 0b1011011, 3: 0b1001111,
    4: 0b1100110, 5: 0b1101101, 6: 0b1111101, 7: 0b0000111,
    8: 0b1111111, 9: 0b1101111, 10: 0b1110111, 11: 0b1111100,
    12: 0b0111001, 13: 0b1011110, 14: 0b1111001, 15: 0b1110001,
}
class HexDecoder:
    def decode(self, nibble): return SEGMENTS[nibble & MASK]

# ---- Quantized analog models, all externally visible values are FP4. ----
class RCFilter4:
    """First-order RC low-pass, fixed-point update with 4-bit output.

    alpha_q4 is alpha*16. The internal accumulator retains fractional
    residue; the exported node value is rounded and clipped to 0..15.
    """
    def __init__(self, alpha_q4=4):
        assert 1 <= alpha_q4 <= 16
        self.alpha = alpha_q4
        self.acc_q4 = 0
    def step(self, input_level):
        target = (input_level & MASK) * 16
        self.acc_q4 += ((target - self.acc_q4) * self.alpha) // 16
        return max(0, min(15, (self.acc_q4 + 8) // 16))

class RelaxationOscillator4:
    """Schmitt-trigger + RC relaxation oscillator in 16 quantized levels.

    The capacitor charges/discharges by one FP4 level per simulation tick.
    Schmitt thresholds are 10 and 4; output toggles at threshold crossings.
    """
    def __init__(self, charge_step=1, discharge_step=1, high=10, low=4):
        self.v = low
        self.out = 0
        self.charge_step = charge_step
        self.discharge_step = discharge_step
        self.high = high
        self.low = low
    def step(self):
        if self.out == 0:
            self.v = min(15, self.v + self.charge_step)
            if self.v >= self.high: self.out = 1
        else:
            self.v = max(0, self.v - self.discharge_step)
            if self.v <= self.low: self.out = 0
        return self.out, self.v

def test_digital_primitives():
    for a in range(16):
        for b in range(16):
            assert and4(a,b) == (a & b)
            assert or4(a,b) == (a | b)
            assert xor4(a,b) == (a ^ b)
            assert mux4(0,a,b) == a and mux4(1,a,b) == b
            s,c = ripple_add4(a,b)
            assert (s + (c << 4)) == a+b
    for a in range(2):
        for b in range(2):
            for c in range(2):
                s,co=full_adder(a,b,c)
                assert s + 2*co == a+b+c

def test_interconnected_system():
    clock_bus, count_bus, display_low_bus, display_high_bus, analog_bus = Bus(), Bus(), Bus(), Bus(), Bus()
    osc, counter, decoder = RelaxationOscillator4(), FourBitCounter(), HexDecoder()
    previous_clock = 0
    rising_edges = 0
    trace = []
    for tick in range(160):
        clock, capacitor = osc.step()
        clock_bus.write(clock)
        edge = clock_bus.read() == 1 and previous_clock == 0
        if edge: rising_edges += 1
        previous_clock = clock_bus.read()
        count_bus.write(counter.clock(edge))
        display_word = decoder.decode(count_bus.read())
        display_low_bus.write(display_word & MASK)
        display_high_bus.write((display_word >> 4) & 0x7)
        analog_bus.write(capacitor)
        trace.append((clock_bus.read(), count_bus.read(),
                      display_low_bus.read(), display_high_bus.read(), analog_bus.read()))
    assert rising_edges >= 5
    assert count_bus.read() == (rising_edges & MASK)
    assert all(0 <= v <= 15 for row in trace for v in (row[0],row[1],row[2],row[4]))
    assert all(0 <= row[3] <= 7 for row in trace)
    assert len({row[1] for row in trace}) > 1
    return trace, rising_edges

def test_rc_filter():
    filt = RCFilter4(alpha_q4=4)
    values = [filt.step(15) for _ in range(32)]
    assert values[0] < 15 and values[-1] == 15
    assert all(a <= b for a,b in zip(values, values[1:]))
    filt.step(0)
    assert 0 <= filt.step(0) <= 15

def main():
    start = time.perf_counter()
    test_digital_primitives()
    trace, edges = test_interconnected_system()
    test_rc_filter()
    elapsed = time.perf_counter() - start
    print("MF-02 digital primitive tests: PASS (all FP4 input combinations)")
    print("MF-02 analog RC filter test: PASS (monotonic step response)")
    print("MF-02 interconnected circuit test: PASS")
    print(f"ticks=160; oscillator rising edges={edges}; final counter={trace[-1][1]}")
    print(f"final display FP4 pair=({trace[-1][2]}, {trace[-1][3]}); final capacitor FP4={trace[-1][4]}")
    print(f"simulation validation time={elapsed*1000:.3f} ms")

if __name__ == "__main__":
    main()
