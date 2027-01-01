"""Compile a small Boolean netlist into a named-index MFTN.

Netlist format:
  inputs: ["a", "b"]
  outputs: ["sum"]
  gates: [{"op": "XOR", "inputs": ["a", "b"], "output": "sum"}]

Each internal wire is represented by a shared dimension-2 index. Boundary
wires remain open indices in the resulting tensor. This frontend is a simple
reference compiler; it is not yet a general HDL parser.
"""
from __future__ import annotations

from mftn import Tensor, boolean_gate


def compile_boolean_circuit(netlist: dict) -> list[Tensor]:
    inputs = list(netlist.get("inputs", []))
    outputs = list(netlist.get("outputs", []))
    gates = list(netlist.get("gates", []))
    if len(set(inputs)) != len(inputs) or len(set(outputs)) != len(outputs):
        raise ValueError("input and output wire names must be unique")
    if set(inputs) & set(outputs):
        # A pass-through output is valid only when explicitly represented by
        # a COPY/identity gate; this keeps boundary conventions unambiguous.
        raise ValueError("input and output names must be distinct")

    producers: dict[str, int] = {}
    consumers: dict[str, int] = {}
    compiled = []
    for position, gate_spec in enumerate(gates):
        op = str(gate_spec["op"]).upper()
        wire_inputs = list(gate_spec["inputs"])
        output = str(gate_spec["output"])
        template = boolean_gate(op)
        expected_arity = template.data.ndim - 1
        if len(wire_inputs) != expected_arity:
            raise ValueError(f"{op} expects {expected_arity} inputs")
        if output in producers or output in inputs:
            raise ValueError(f"wire {output!r} has multiple drivers")
        producers[output] = position
        for wire in wire_inputs:
            consumers[wire] = consumers.get(wire, 0) + 1
        if op == "COPY":
            # COPY's tensor has two output legs. This compact netlist format
            # models it as a gate with two explicitly named destination wires.
            raise ValueError("COPY requires outputs=[wire0, wire1] and is not yet in netlist frontend")
        indices = tuple(wire_inputs) + (output,)
        compiled.append(Tensor(template.data, indices))

    available = set(inputs) | set(producers)
    for gate_spec in gates:
        for wire in gate_spec["inputs"]:
            if wire not in available:
                raise ValueError(f"wire {wire!r} is used before it is produced")
    for wire in outputs:
        if wire not in available:
            raise ValueError(f"output wire {wire!r} is not driven")
    for wire, count in consumers.items():
        if count > 1:
            raise ValueError(
                f"wire {wire!r} has fan-out {count}; insert an explicit COPY node"
            )
    for wire in producers:
        if wire not in consumers and wire not in outputs:
            raise ValueError(f"unobserved internal wire {wire!r}")
    return compiled
