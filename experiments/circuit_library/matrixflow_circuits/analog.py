"""Quantized analog-inspired components using FP4 external signals."""
from .core import Component

class RCFilter(Component):
    """First-order low-pass; Q4 internal accumulator, FP4 input/output."""
    sequential = True
    def __init__(self, name, alpha_q4=4, initial=0):
        if not 1 <= alpha_q4 <= 16: raise ValueError("alpha_q4 must be 1..16")
        super().__init__(name, {"vin": 0}, {"vout": initial})
        self.alpha_q4 = alpha_q4
        self.acc_q4 = initial * 16
    def tick(self, p):
        target = p["vin"] * 16
        self.acc_q4 += ((target - self.acc_q4) * self.alpha_q4) // 16
        self.outputs["vout"] = max(0, min(15, (self.acc_q4 + 8) // 16))

class SchmittOscillator(Component):
    """Behavioural relaxation oscillator with quantized capacitor voltage."""
    sequential = True
    def __init__(self, name, charge_step=1, discharge_step=1, high=10, low=4):
        if not (0 <= low < high <= 15): raise ValueError("require 0 <= low < high <= 15")
        super().__init__(name, {}, {"clock": 0, "capacitor": low})
        self.charge_step, self.discharge_step = charge_step, discharge_step
        self.high, self.low = high, low
        self.voltage, self.level = low, 0
    def tick(self, p):
        if self.level == 0:
            self.voltage = min(15, self.voltage + self.charge_step)
            if self.voltage >= self.high: self.level = 1
        else:
            self.voltage = max(0, self.voltage - self.discharge_step)
            if self.voltage <= self.low: self.level = 0
        self.outputs.update(clock=self.level, capacitor=self.voltage)

class DiodeClipper(Component):
    """Simple forward-drop and upper-rail clipping model."""
    def __init__(self, name, forward_drop=2, rail=15):
        super().__init__(name, {"vin": 0}, {"vout": 0})
        self.forward_drop, self.rail = forward_drop, rail
    def evaluate(self, p):
        return {"vout": max(0, min(self.rail, p["vin"] - self.forward_drop))}

class TransistorSwitch(Component):
    """Behavioural NPN low-side switch: FP4 base threshold controls collector."""
    def __init__(self, name, threshold=8, supply=15):
        super().__init__(name, {"base": 0}, {"collector": supply, "conducting": 0})
        self.threshold, self.supply = threshold, supply
    def evaluate(self, p):
        on = p["base"] >= self.threshold
        return {"collector": 0 if on else self.supply, "conducting": int(on)}
