"""Exact tree tensor-network execution for fan-out-free Boolean gate trees.

This is a compact local-tensor representation, not a dense truth-table
compiler. Each internal node stores a 2x2x2 Boolean gate tensor; leaf input
modes remain independent. Bottom-up contraction returns a two-entry message
for each subtree, enabling exact model counting in O(number of gates).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class TreeNode:
    """One input leaf or one binary Boolean gate in a rooted expression tree."""
    wire: str
    op: Optional[str] = None
    left: Optional["TreeNode"] = None
    right: Optional["TreeNode"] = None
    truth_tensor: Optional[np.ndarray] = None

    @property
    def is_leaf(self) -> bool:
        return self.op is None


@dataclass(frozen=True)
class BooleanTreeNetwork:
    root: TreeNode
    input_names: tuple[str, ...]
    gate_count: int
    local_tensor_elements: int


def _gate_tensor(op: str) -> np.ndarray:
    tensor = np.zeros((2, 2, 2), dtype=np.int8)
    for left in (0, 1):
        for right in (0, 1):
            if op == "AND":
                output = left & right
            elif op == "OR":
                output = left | right
            elif op == "XOR":
                output = left ^ right
            else:
                output = 1 ^ (left & right)
            tensor[left, right, output] = 1
    return tensor


def compile_boolean_tree(netlist: dict) -> BooleanTreeNetwork:
    """Compile a single-output, fan-out-free binary Boolean tree.

    Supported gates: AND, OR, XOR, NAND. Every declared input must be used
    exactly once as a leaf; every non-root gate output must have one parent.
    Reused wires, implicit fan-out, cycles, disconnected gates and unknown
    wires are rejected rather than silently converted into hyperedges.
    """
    inputs = list(netlist.get("inputs", []))
    outputs = list(netlist.get("outputs", []))
    gates = list(netlist.get("gates", []))
    if not inputs or len(set(inputs)) != len(inputs):
        raise ValueError("tree requires unique declared input wires")
    if len(outputs) != 1 or outputs[0] in inputs:
        raise ValueError("tree requires exactly one non-input output")
    if any(not isinstance(w, str) or not w for w in inputs + outputs):
        raise ValueError("wire names must be non-empty strings")

    gate_by_output = {}
    for spec in gates:
        op = str(spec.get("op", "")).upper()
        if op not in {"AND", "OR", "XOR", "NAND"}:
            raise ValueError("tree supports binary AND/OR/XOR/NAND gates only")
        args = list(spec.get("inputs", []))
        output = spec.get("output")
        if len(args) != 2 or args[0] == args[1]:
            raise ValueError("each tree gate requires two distinct input wires")
        if not isinstance(output, str) or not output or output in inputs:
            raise ValueError("gate output must be a unique non-input wire")
        if output in gate_by_output:
            raise ValueError(f"wire {output!r} has multiple drivers")
        gate_by_output[output] = (op, tuple(args))

    root_wire = outputs[0]
    if root_wire not in gate_by_output:
        raise ValueError("declared output is not produced by a gate")

    consumers = {}
    for output, (_, args) in gate_by_output.items():
        for wire in args:
            consumers[wire] = consumers.get(wire, 0) + 1
    for wire, count in consumers.items():
        if count != 1:
            raise ValueError(f"wire {wire!r} has fan-out; explicit COPY is outside tree scope")
    for wire in inputs:
        if consumers.get(wire, 0) != 1:
            raise ValueError(f"input wire {wire!r} must be used exactly once")
    for wire in gate_by_output:
        expected = 0 if wire == root_wire else 1
        if consumers.get(wire, 0) != expected:
            raise ValueError(f"gate wire {wire!r} is disconnected or has invalid parent count")

    visiting = set()
    built = {}
    def build(wire: str) -> TreeNode:
        if wire in inputs:
            return TreeNode(wire=wire)
        if wire not in gate_by_output:
            raise ValueError(f"undefined input wire {wire!r}")
        if wire in visiting:
            raise ValueError("cycle detected in Boolean tree")
        if wire in built:
            raise ValueError(f"wire {wire!r} is shared; tree must not contain fan-out")
        visiting.add(wire)
        op, args = gate_by_output[wire]
        node = TreeNode(
            wire=wire, op=op, left=build(args[0]), right=build(args[1]),
            truth_tensor=_gate_tensor(op),
        )
        visiting.remove(wire)
        built[wire] = node
        return node

    root = build(root_wire)
    if len(built) != len(gate_by_output):
        raise ValueError("netlist contains gates not reachable from the declared output")
    if set(inputs) != {node.wire for node in _leaves(root)}:
        raise ValueError("declared inputs do not match tree leaves")
    return BooleanTreeNetwork(
        root=root,
        input_names=tuple(inputs),
        gate_count=len(gate_by_output),
        local_tensor_elements=sum(node.truth_tensor.size for node in _walk_gates(root)),
    )


def _walk_gates(node: TreeNode):
    if node.is_leaf:
        return
    yield node
    yield from _walk_gates(node.left)
    yield from _walk_gates(node.right)


def _leaves(node: TreeNode):
    if node.is_leaf:
        yield node
        return
    yield from _leaves(node.left)
    yield from _leaves(node.right)


def evaluate_tree(network: BooleanTreeNetwork, assignment: dict[str, int]) -> int:
    """Evaluate one assignment recursively using local gate truth functions."""
    if set(assignment) != set(network.input_names):
        raise ValueError("assignment keys must exactly match declared tree inputs")
    if any(value not in (0, 1) for value in assignment.values()):
        raise ValueError("assignment values must be Boolean")

    def visit(node):
        if node.is_leaf:
            return assignment[node.wire]
        left, right = visit(node.left), visit(node.right)
        if node.op == "AND":
            return left & right
        if node.op == "OR":
            return left | right
        if node.op == "XOR":
            return left ^ right
        return 1 ^ (left & right)

    return int(visit(network.root))


def count_tree_models(network: BooleanTreeNetwork, expected_output: int = 1) -> int:
    """Exact #model count by bottom-up tensor-message contraction.

    A leaf contributes [1, 1], one assignment for each Boolean state. An
    internal gate contracts its 2x2x2 truth tensor against the two child
    count-vectors. Python integers preserve arbitrary-precision counts.
    """
    if expected_output not in (0, 1):
        raise ValueError("expected_output must be Boolean")

    def message(node):
        if node.is_leaf:
            return (1, 1)
        left, right = message(node.left), message(node.right)
        counts = [0, 0]
        for a in (0, 1):
            for b in (0, 1):
                for out in (0, 1):
                    counts[out] += (
                        int(node.truth_tensor[a, b, out]) * left[a] * right[b]
                    )
        return tuple(counts)

    return int(message(network.root)[expected_output])
