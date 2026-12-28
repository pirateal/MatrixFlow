import unittest
from matrixflow_circuits import (Adder4, Circuit, Counter4, DiodeClipper,
    Gate2, HexDecoder, InputPort, Inverter, Mux2, RCFilter,
    Register4, SchmittOscillator, TransistorSwitch, build_alu4)

class DigitalTests(unittest.TestCase):
    def test_all_fp4_gate_pairs(self):
        for op, fn in (("and", lambda a,b:a&b), ("or", lambda a,b:a|b),
                       ("xor", lambda a,b:a^b),
                       ("nand", lambda a,b:(~(a&b))&15),
                       ("nor", lambda a,b:(~(a|b))&15)):
            gate = Gate2("g", op)
            for a in range(16):
                for b in range(16):
                    self.assertEqual(gate.evaluate({"a":a,"b":b})["y"], fn(a,b))
    def test_inverter_mux_adder_exhaustive(self):
        inv = Inverter("inv")
        for a in range(16):
            self.assertEqual(inv.evaluate({"a":a})["y"], (~a)&15)
        mux = Mux2("mux")
        for s in range(2):
            for a in range(16):
                for b in range(16):
                    self.assertEqual(mux.evaluate({"select":s,"a":a,"b":b})["y"], b if s else a)
        adder = Adder4("add")
        for a in range(16):
            for b in range(16):
                for ci in range(2):
                    got = adder.evaluate({"a":a,"b":b,"carry_in":ci})
                    self.assertEqual(got["sum"] + 16*got["carry_out"], a+b+ci)

    def test_connected_adder_graph(self):
        c = Circuit("adder")
        a,b,add = c.add(InputPort("a")),c.add(InputPort("b")),c.add(Adder4("sum"))
        c.connect(a,"out",add,"a"); c.connect(b,"out",add,"b")
        a.set(13); b.set(7); c.propagate()
        self.assertEqual(add.outputs, {"sum":4,"carry_out":1})

    def test_counter_decoder_wiring(self):
        c = Circuit("clocked-display")
        osc = c.add(SchmittOscillator("osc"))
        counter = c.add(Counter4("counter"))
        decoder = c.add(HexDecoder("display"))
        c.connect(osc,"clock",counter,"clock")
        c.connect(counter,"q",decoder,"nibble")
        rising = 0
        for _ in range(160):
            old = osc.outputs["clock"]
            c.step()
            if not old and osc.outputs["clock"]: rising += 1
        self.assertGreaterEqual(rising,5)
        self.assertEqual(counter.outputs["q"], rising & 15)
        self.assertEqual(decoder.outputs["segments_lo"] | (decoder.outputs["segments_hi"] << 4),
                         HexDecoder.SEGMENTS[counter.outputs["q"]])


    def test_composed_alu_exhaustive(self):
        c = Circuit("composed-alu")
        alu = build_alu4(c)
        operations = (
            lambda a, b: a & b,
            lambda a, b: a | b,
            lambda a, b: a ^ b,
            lambda a, b: a + b,
        )
        for op, fn in enumerate(operations):
            for a in range(16):
                for b in range(16):
                    alu["a"].set(a)
                    alu["b"].set(b)
                    alu["op"].set(op)
                    c.propagate()
                    expected = fn(a, b)
                    self.assertEqual(alu["result"].outputs["y"], expected & 15)
                    if op == 3:
                        self.assertEqual(alu["carry"].outputs["carry_out"],
                                         (expected >> 4) & 1)

class AnalogTests(unittest.TestCase):
    def test_rc_step_response(self):
        c = Circuit("rc")
        src = c.add(InputPort("source", 15))
        rc = c.add(RCFilter("filter", alpha_q4=4))
        c.connect(src,"out",rc,"vin")
        samples=[]
        for _ in range(32):
            c.step(); samples.append(rc.outputs["vout"])
        self.assertEqual(samples[-1],15)
        self.assertTrue(all(a <= b for a,b in zip(samples,samples[1:])))
    def test_transistor_switch_and_diode(self):
        c = Circuit("analogue-primitives")
        src = c.add(InputPort("base", 0))
        sw = c.add(TransistorSwitch("npn"))
        diode = c.add(DiodeClipper("diode", forward_drop=2))
        c.connect(src,"out",sw,"base")
        c.connect(src,"out",diode,"vin")
        src.set(7); c.propagate()
        self.assertEqual(sw.outputs["conducting"],0)
        self.assertEqual(sw.outputs["collector"],15)
        self.assertEqual(diode.outputs["vout"],5)
        src.set(12); c.propagate()
        self.assertEqual(sw.outputs["conducting"],1)
        self.assertEqual(sw.outputs["collector"],0)
        self.assertEqual(diode.outputs["vout"],10)

class SafetyTests(unittest.TestCase):
    def test_combinational_loop_rejected(self):
        c=Circuit("loop"); a=c.add(Gate2("a","and")); b=c.add(Gate2("b","or"))
        c.connect(a,"y",b,"a"); c.connect(b,"y",a,"a")
        with self.assertRaisesRegex(ValueError,"combinational loop"): c.propagate()
    def test_double_driven_input_rejected(self):
        c=Circuit("double"); a=c.add(InputPort("a")); b=c.add(InputPort("b")); g=c.add(Gate2("g","xor"))
        c.connect(a,"out",g,"a")
        with self.assertRaisesRegex(ValueError,"already connected"): c.connect(b,"out",g,"a")

if __name__ == "__main__": unittest.main()
