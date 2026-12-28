"""Composable circuit builders made from the primitive component graph."""
from .core import Circuit, Component
from .digital import Gate2, Adder4, Mux2, InputPort


def build_alu4(circuit: Circuit, prefix: str = "alu"):
    """Add a 4-bit ALU graph to *circuit*.

    Inputs: a, b (FP4 words), op (0=AND, 1=OR, 2=XOR, 3=ADD).
    Outputs: result (FP4 word); adder carry_out is meaningful when op=3 (ADD).

    The ALU is not a monolithic arithmetic instruction: its result path is
    wired from gate/adder primitives and a two-level mux tree.
    Returns a dict of externally useful component handles.
    """
    a = circuit.add(InputPort(f"{prefix}_a"))
    b = circuit.add(InputPort(f"{prefix}_b"))
    op = circuit.add(InputPort(f"{prefix}_op"))

    and_gate = circuit.add(Gate2(f"{prefix}_and", "and"))
    or_gate = circuit.add(Gate2(f"{prefix}_or", "or"))
    xor_gate = circuit.add(Gate2(f"{prefix}_xor", "xor"))
    adder = circuit.add(Adder4(f"{prefix}_adder"))

    for gate in (and_gate, or_gate, xor_gate, adder):
        circuit.connect(a, "out", gate, "a")
        circuit.connect(b, "out", gate, "b")

    # op bit 0 chooses within each pair; op bit 1 chooses the pair.
    low_pair = circuit.add(Mux2(f"{prefix}_logic_mux"))
    high_pair = circuit.add(Mux2(f"{prefix}_arith_mux"))
    result_mux = circuit.add(Mux2(f"{prefix}_result_mux"))
    circuit.connect(op, "out", low_pair, "select")
    circuit.connect(and_gate, "y", low_pair, "a")
    circuit.connect(or_gate, "y", low_pair, "b")
    circuit.connect(op, "out", high_pair, "select")
    circuit.connect(xor_gate, "y", high_pair, "a")
    circuit.connect(adder, "sum", high_pair, "b")
    circuit.connect(op, "out", result_mux, "select")
    circuit.connect(low_pair, "y", result_mux, "a")
    circuit.connect(high_pair, "y", result_mux, "b")

    # The Mux2 select uses bit 0. Convert op[1] into a one-bit select word
    # with a tiny combinational component so all four operation codes work.
    class OpHighBit(Component):
        def __init__(self, name):
            super().__init__(name, {"op": 0}, {"y": 0})
        def evaluate(self, pins):
            return {"y": (pins["op"] >> 1) & 1}

    high_bit = circuit.add(OpHighBit(f"{prefix}_op_high_bit"))
    circuit.connect(op, "out", high_bit, "op")
    circuit.connect(high_bit, "y", result_mux, "select")

    return {"a": a, "b": b, "op": op, "result": result_mux,
            "adder": adder, "carry": adder}
