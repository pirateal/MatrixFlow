"""A small circuit assembled only by connecting reusable component pins."""
from matrixflow_circuits import Circuit, Counter4, HexDecoder, SchmittOscillator

circuit = Circuit("FP4 oscillator-counter-display")
osc = circuit.add(SchmittOscillator("clock_source"))
counter = circuit.add(Counter4("event_counter"))
display = circuit.add(HexDecoder("hex_display"))
circuit.connect(osc, "clock", counter, "clock")
circuit.connect(counter, "q", display, "nibble")

for tick in range(160):
    circuit.step()

segments = display.outputs["segments_lo"] | (display.outputs["segments_hi"] << 4)
print(f"ticks=160 counter={counter.outputs['q']} segments=0x{segments:02x}")
