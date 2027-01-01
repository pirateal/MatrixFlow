"""Compile a small Boolean netlist into a named-index MFTN.

Netlist format:
  inputs: ["a", "b"]
  outputs: ["z"]
  gates: [
    {"op": "XOR", "inputs": ["a", "b"], "output": "x"},
    {"op": "COPY", "inputs": ["x"], "outputs": ["x0", "x1"]},
    {"op": "AND", "inputs": ["x0", "x1"], "output": "z"}
  ]

A COPY node is the explicit fan-out primitive: one input wire is copied to
two separately named output wires. Every wire may have at most one consumer;
fan-out must be represented by COPY. Boundary wires remain open tensor legs.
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
        raise ValueError("input and output names must be distinct")

    producers: set[str] = set()
    consumers: dict[str, int] = {}
    compiled: list[Tensor] = []
    available = set(inputs)

    for position, gate_spec in enumerate(gates):
        op = str(gate_spec["op"]).upper()
        wire_inputs = list(gate_spec["inputs"])
        template = boolean_gate(op)
        # COPY has one input and two output legs; other gates have one output.
        expected_arity = 1 if op == "COPY" else template.data.ndim - 1
        if len(wire_inputs) != expected_arity:
            raise ValueError(f"{op} expects {expected_arity} inputs")
        if len(set(wire_inputs)) != len(wire_inputs):
            raise ValueError("a gate cannot connect the same wire to multiple input legs")
        for wire in wire_inputs:
            if wire not in available:
                raise ValueError(f"wire {wire!r} is used before it is produced")

        if op == "COPY":
            if "output" in gate_spec or "outputs" not in gate_spec:
                raise ValueError("COPY requires exactly two named outputs")
            wire_outputs = list(gate_spec["outputs"])
            if len(wire_outputs) != 2 or len(set(wire_outputs)) != 2:
                raise ValueError("COPY requires two distinct output wires")
        else:
            if "outputs" in gate_spec or "output" not in gate_spec:
                raise ValueError(f"{op} requires one named 'output'")
            wire_outputs = [str(gate_spec["output"])]

        for wire in wire_outputs:
            if wire in available or wire in producers:
                raise ValueError(f"wire {wire!r} has multiple drivers")
        producers.update(wire_outputs)
        available.update(wire_outputs)

        for wire in wire_inputs:
            consumers[wire] = consumers.get(wire, 0) + 1

        compiled.append(Tensor(
            template.data,
            tuple(wire_inputs + wire_outputs),
        ))

    for wire in outputs:
        if wire not in available:
            raise ValueError(f"output wire {wire!r} is not driven")
        if consumers.get(wire, 0):
            raise ValueError(
                f"output wire {wire!r} is also consumed; insert COPY to branch it"
            )
    for wire, count in consumers.items():
        if count > 1:
            raise ValueError(
                f"wire {wire!r} has fan-out {count}; insert an explicit COPY node"
            )
    for wire in producers:
        if wire not in consumers and wire not in outputs:
            raise ValueError(f"unobserved internal wire {wire!r}")
    return compiled


def evaluate_boolean_circuit(netlist: dict, values: dict[str, int]) -> dict[str, int]:
    """Independent scalar reference evaluator for supported netlists.

    This deliberately evaluates gate functions directly rather than using
    tensor contraction, providing an oracle for exhaustive small-circuit tests.
    """
    input_names = list(netlist.get("inputs", []))
    if set(values) != set(input_names):
        raise ValueError("values must provide exactly the declared circuit inputs")
    wires: dict[str, int] = {}
    for name in input_names:
        value = values[name]
        if value not in (0, 1):
            raise ValueError(f"input {name!r} must be Boolean")
        wires[name] = int(value)

    for gate in netlist.get("gates", []):
        op = str(gate["op"]).upper()
        args = [wires[name] for name in gate["inputs"]]
        if op == "AND":
            result = args[0] & args[1]
        elif op == "OR":
            result = args[0] | args[1]
        elif op == "XOR":
            result = args[0] ^ args[1]
        elif op == "NAND":
            result = 1 ^ (args[0] & args[1])
        elif op == "NOT":
            result = 1 ^ args[0]
        elif op == "COPY":
            names = list(gate["outputs"])
            if len(names) != 2:
                raise ValueError("COPY requires two outputs")
            wires[names[0]] = args[0]
            wires[names[1]] = args[0]
            continue
        else:
            raise ValueError(f"unsupported Boolean gate: {op}")
        wires[str(gate["output"])] = result
    return {name: wires[name] for name in netlist.get("outputs", [])}


def compile_boolean_network(netlist: dict):
    """Compile a Boolean netlist into the validated named-index MFTN IR."""
    from network_ir import TensorNetwork

    tensors = compile_boolean_circuit(netlist)
    open_indices = tuple(
        list(netlist.get("inputs", [])) + list(netlist.get("outputs", []))
    )
    return TensorNetwork(tuple(tensors), open_indices)
