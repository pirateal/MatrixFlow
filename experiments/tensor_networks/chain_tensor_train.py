"""Direct tensor-train construction for linear Boolean gate chains.

This specialized compiler maps local gate tensors to an MPS/TT directly,
without first materializing the full truth-table tensor.
"""
from __future__ import annotations

import numpy as np

from mftn import boolean_gate
from tensor_train import TensorTrain, reconstruct


def _validate_chain_netlist(netlist: dict):
    """Validate the strict chain schema without constructing dense gate tensors."""
    inputs = list(netlist.get("inputs", []))
    outputs = list(netlist.get("outputs", []))
    gates = list(netlist.get("gates", []))
    if len(inputs) < 2:
        raise ValueError("a Boolean chain requires at least two inputs")
    if any(not isinstance(name, str) or not name for name in inputs + outputs):
        raise ValueError("wire names must be non-empty strings")
    if len(set(inputs)) != len(inputs) or len(set(outputs)) != len(outputs):
        raise ValueError("input and output wire names must be unique")
    if set(inputs) & set(outputs):
        raise ValueError("input and output names must be distinct")
    if len(outputs) != 1 or len(gates) != len(inputs) - 1:
        raise ValueError("chain requires one output and exactly n-1 binary gates")

    previous_wire = None
    operations = []
    produced = set()
    for position, gate_spec in enumerate(gates):
        op = str(gate_spec["op"]).upper()
        if op not in {"AND", "OR", "XOR", "NAND"}:
            raise ValueError("chain supports binary AND/OR/XOR/NAND gates only")
        wire_inputs = list(gate_spec["inputs"])
        if any(not isinstance(name, str) or not name for name in wire_inputs):
            raise ValueError("gate input wire names must be non-empty strings")
        expected_inputs = (
            inputs[:2] if position == 0
            else [previous_wire, inputs[position + 1]]
        )
        if wire_inputs != expected_inputs:
            if position == 0:
                raise ValueError("first gate must consume the first two declared inputs")
            raise ValueError("gate sequence is not a single-input-advance chain")
        output = gate_spec.get("output")
        if not isinstance(output, str) or not output:
            raise ValueError("each chain gate must have one named output")
        if output in inputs or output in produced:
            raise ValueError(f"wire {output!r} has multiple drivers")
        produced.add(output)
        operations.append(op)
        previous_wire = output

    if outputs != [previous_wire]:
        raise ValueError("the declared output must be the final chain wire")
    return inputs, gates, operations

def compile_boolean_chain_to_tt(netlist: dict) -> TensorTrain:
    """Compile a strict two-input gate chain into exact grouped-mode TT cores.

    The first two Boolean inputs are grouped into one physical mode of size 4;
    remaining inputs and the final output are binary physical modes. This
    avoids a global dense truth tensor while retaining exact local gate data.
    """
    inputs, gates, operations = _validate_chain_netlist(netlist)
    cores = [boolean_gate(operations[0]).data.reshape(1, 4, 2).copy()]
    for op in operations[1:]:
        cores.append(boolean_gate(op).data.copy())

    identity = np.zeros((2, 2, 1), dtype=np.int8)
    identity[0, 0, 0] = 1
    identity[1, 1, 0] = 1
    cores.append(identity)

    grouped_shape = (4,) + (2,) * (len(inputs) - 2) + (2,)
    return TensorTrain(grouped_shape, tuple(cores), 0.0)


def count_chain_models_dp(netlist: dict, expected_output: int = 1) -> int:
    """Fast exact two-state DP for the supported linear Boolean chain."""
    if expected_output not in (0, 1):
        raise ValueError("expected_output must be Boolean")
    _, _, operations = _validate_chain_netlist(netlist)

    def apply(op, left, right):
        if op == "AND":
            return left & right
        if op == "OR":
            return left | right
        if op == "XOR":
            return left ^ right
        return 1 ^ (left & right)  # NAND

    counts = [0, 0]
    for left in (0, 1):
        for right in (0, 1):
            counts[apply(operations[0], left, right)] += 1
    for op in operations[1:]:
        next_counts = [0, 0]
        for previous in (0, 1):
            for bit in (0, 1):
                next_counts[apply(op, previous, bit)] += counts[previous]
        counts = next_counts
    return counts[expected_output]

def reconstruct_chain_truth_tensor(train: TensorTrain, input_width: int) -> np.ndarray:
    """Expand grouped first-input mode into the conventional binary truth tensor."""
    if input_width < 2:
        raise ValueError("input_width must be at least two")
    expected_grouped_shape = (4,) + (2,) * (input_width - 2) + (2,)
    if train.shape != expected_grouped_shape:
        raise ValueError("TT shape does not match the declared chain input width")
    return reconstruct(train).reshape((2,) * (input_width + 1))


def evaluate_chain_tt(
    train: TensorTrain, input_bits: tuple[int, ...], output_bit: int
) -> int:
    """Evaluate one truth-tensor entry directly from TT cores without expansion."""
    if len(input_bits) < 2 or any(bit not in (0, 1) for bit in input_bits):
        raise ValueError("input_bits must contain at least two Boolean values")
    if output_bit not in (0, 1):
        raise ValueError("output_bit must be Boolean")
    width = len(input_bits)
    expected_shape = (4,) + (2,) * (width - 2) + (2,)
    if train.shape != expected_shape:
        raise ValueError("input width does not match TT shape")

    state = train.cores[0][0, input_bits[0] * 2 + input_bits[1], :]
    for position, bit in enumerate(input_bits[2:]):
        core = train.cores[position + 1]
        state = state @ core[:, bit, :]
    output_core = train.cores[-1]
    value = state @ output_core[:, output_bit, 0]
    return int(round(float(value)))


def count_tt_models(train: TensorTrain, expected_output: int = 1) -> int:
    """Contract precompiled chain-TT physical modes with exact Python integers."""
    if expected_output not in (0, 1):
        raise ValueError("expected_output must be Boolean")
    if len(train.shape) < 2 or train.shape[0] != 4 or train.shape[-1] != 2:
        raise ValueError("tensor train is not in the Boolean-chain grouped-mode format")

    state = [
        int(value)
        for value in np.sum(train.cores[0][0, :, :], axis=0)
    ]
    for core in train.cores[1:-1]:
        transition = np.sum(core, axis=1)
        state = [
            sum(
                state[left] * int(transition[left, right])
                for left in range(len(state))
            )
            for right in range(core.shape[2])
        ]
    output_core = train.cores[-1]
    count = sum(
        state[left] * int(output_core[left, expected_output, 0])
        for left in range(len(state))
    )
    total = 1 << len(train.shape)
    if not 0 <= count <= total:
        raise AssertionError("TT model count outside input assignment range")
    return int(count)


def count_chain_models_via_tt(netlist: dict, expected_output: int = 1) -> int:
    """Compile a Boolean chain to TT, then count without dense expansion."""
    train = compile_boolean_chain_to_tt(netlist)
    return count_tt_models(train, expected_output)
