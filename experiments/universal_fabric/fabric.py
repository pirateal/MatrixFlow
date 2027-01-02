"""CPU-only software-defined logic fabric prototype.

A LUT2 node stores one of the 16 possible two-input Boolean functions in a
4-bit truth-table descriptor.  Nodes are connected by named wires and are
evaluated by an event queue.  Coordinates are descriptive placement metadata;
they do not pretend to create physical cache banks or hardware wires.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Mapping


class FabricError(ValueError):
    """Invalid circuit description or evaluation input."""


def lut2(a: int, b: int, truth_table: int) -> int:
    """Evaluate a 2-input LUT; bit index is (a << 1) | b."""
    if a not in (0, 1) or b not in (0, 1):
        raise FabricError("LUT2 inputs must be binary")
    if not 0 <= truth_table <= 0xF:
        raise FabricError("LUT2 truth table must fit in four bits")
    return (truth_table >> ((a << 1) | b)) & 1


LUT_AND = 0b1000
LUT_OR = 0b1110
LUT_XOR = 0b0110
LUT_NOT_A = 0b0011
LUT_NOT_B = 0b0101


@dataclass(frozen=True)
class LUT2Node:
    name: str
    input_a: str
    input_b: str
    truth_table: int
    coordinate: tuple[int, ...] = ()


class Fabric:
    """A reconfigurable acyclic network of LUT2 nodes."""

    def __init__(
        self,
        inputs: set[str],
        nodes: list[LUT2Node],
        outputs: Mapping[str, str],
        *,
        layout_name: str = "flat",
    ) -> None:
        self.inputs = frozenset(inputs)
        self.nodes = tuple(nodes)
        self.outputs = dict(outputs)
        self.layout_name = layout_name
        self.last_evaluation_count = 0
        self._node_by_name = {node.name: node for node in self.nodes}
        if len(self._node_by_name) != len(self.nodes):
            raise FabricError("duplicate node name")
        if self.inputs.intersection(self._node_by_name):
            raise FabricError("input and node names must be distinct")
        for node in self.nodes:
            if not 0 <= node.truth_table <= 0xF:
                raise FabricError(f"{node.name}: truth table must fit in four bits")
        known = set(self.inputs) | set(self._node_by_name)
        for node in self.nodes:
            if node.input_a not in known or node.input_b not in known:
                raise FabricError(f"{node.name}: references an unknown wire")
        for label, wire in self.outputs.items():
            if wire not in known:
                raise FabricError(f"output {label}: references an unknown wire")
        self._fanout: dict[str, list[str]] = {wire: [] for wire in known}
        for node in self.nodes:
            self._fanout[node.input_a].append(node.name)
            if node.input_b != node.input_a:
                self._fanout[node.input_b].append(node.name)
        self._validate_acyclic()

    def _validate_acyclic(self) -> None:
        indegree = {node.name: 0 for node in self.nodes}
        for node in self.nodes:
            dependencies = {wire for wire in (node.input_a, node.input_b)
                            if wire in self._node_by_name}
            indegree[node.name] += len(dependencies)
        ready = deque(name for name, degree in indegree.items() if degree == 0)
        visited = 0
        while ready:
            name = ready.popleft()
            visited += 1
            for child in self._fanout[name]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
        if visited != len(self.nodes):
            raise FabricError("combinational cycle detected; feedback needs an explicit state element")

    def evaluate(self, input_values: Mapping[str, int]) -> dict[str, int]:
        missing = self.inputs.difference(input_values)
        extra = set(input_values).difference(self.inputs)
        if missing or extra:
            raise FabricError(f"input mismatch; missing={sorted(missing)}, extra={sorted(extra)}")
        values: dict[str, int] = {}
        for name in self.inputs:
            value = input_values[name]
            if value not in (0, 1):
                raise FabricError(f"{name}: input must be binary")
            values[name] = value

        # Only nodes reached by an input event are scheduled.  A changed node
        # emits an event to its fanout.  The DAG validation guarantees termination.
        queue = deque()
        scheduled: set[str] = set()

        def schedule_from(wire: str) -> None:
            for node_name in self._fanout[wire]:
                if node_name not in scheduled:
                    scheduled.add(node_name)
                    queue.append(node_name)

        for name in self.inputs:
            schedule_from(name)

        evaluations = 0
        while queue:
            name = queue.popleft()
            scheduled.remove(name)
            node = self._node_by_name[name]
            if node.input_a not in values or node.input_b not in values:
                continue
            result = lut2(values[node.input_a], values[node.input_b], node.truth_table)
            evaluations += 1
            changed = name not in values or values[name] != result
            values[name] = result
            if changed:
                schedule_from(name)

        self.last_evaluation_count = evaluations
        return {label: values[wire] for label, wire in self.outputs.items()}

    def reconfigured(self, truth_tables: Mapping[str, int], *, layout_name: str | None = None) -> "Fabric":
        """Return a new fabric with selected LUT descriptors replaced."""
        unknown = set(truth_tables).difference(self._node_by_name)
        if unknown:
            raise FabricError(f"cannot reconfigure unknown nodes: {sorted(unknown)}")
        changed_nodes = [
            LUT2Node(
                node.name,
                node.input_a,
                node.input_b,
                truth_tables.get(node.name, node.truth_table),
                node.coordinate,
            )
            for node in self.nodes
        ]
        return Fabric(
            set(self.inputs),
            changed_nodes,
            self.outputs,
            layout_name=layout_name or self.layout_name,
        )

    def with_layout(self, coordinates: Mapping[str, tuple[int, ...]], name: str) -> "Fabric":
        """Return the same logical circuit with alternate placement metadata."""
        unknown = set(coordinates).difference(self._node_by_name)
        if unknown:
            raise FabricError(f"coordinates supplied for unknown nodes: {sorted(unknown)}")
        placed = [
            LUT2Node(node.name, node.input_a, node.input_b, node.truth_table,
                     coordinates.get(node.name, node.coordinate))
            for node in self.nodes
        ]
        return Fabric(set(self.inputs), placed, self.outputs, layout_name=name)


def make_full_adder() -> Fabric:
    """Construct a full adder from five reusable LUT2 elements."""
    nodes = [
        LUT2Node("propagate", "a", "b", LUT_XOR, (0, 0)),
        LUT2Node("sum", "propagate", "cin", LUT_XOR, (1, 0)),
        LUT2Node("generate", "a", "b", LUT_AND, (0, 1)),
        LUT2Node("carry_mix", "propagate", "cin", LUT_AND, (1, 1)),
        LUT2Node("carry", "generate", "carry_mix", LUT_OR, (2, 0)),
    ]
    return Fabric({"a", "b", "cin"}, nodes, {"sum": "sum", "cout": "carry"})


def make_ripple_adder(width: int = 8) -> Fabric:
    """Build a width-bit ripple adder as a composition of LUT2 elements."""
    if width < 1:
        raise FabricError("width must be positive")
    inputs = {"cin"}
    nodes: list[LUT2Node] = []
    carry = "cin"
    outputs: dict[str, str] = {}
    for bit in range(width):
        a, b = f"a{bit}", f"b{bit}"
        inputs.update((a, b))
        p, s = f"p{bit}", f"s{bit}"
        g, h, c = f"g{bit}", f"h{bit}", f"c{bit + 1}"
        nodes.extend([
            LUT2Node(p, a, b, LUT_XOR, (bit, 0)),
            LUT2Node(s, p, carry, LUT_XOR, (bit, 1)),
            LUT2Node(g, a, b, LUT_AND, (bit, 2)),
            LUT2Node(h, p, carry, LUT_AND, (bit, 3)),
            LUT2Node(c, g, h, LUT_OR, (bit, 4)),
        ])
        outputs[f"s{bit}"] = s
        carry = c
    outputs["cout"] = carry
    return Fabric(inputs, nodes, outputs, layout_name=f"{width}x1-ripple")


def pack_sum(outputs: Mapping[str, int], width: int) -> int:
    return sum(outputs[f"s{bit}"] << bit for bit in range(width))
