"""MatrixFlow Virtual Integrated Circuit (VIC): a small executable circuit DAG.

This first version is a deterministic software circuit simulator. Circuit nodes
consume named byte buffers and produce byte buffers. It is deliberately
transport-independent so the same graph can later be partitioned across TCP
workers, MPI ranks, or hardware tiles.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mf_tcp_protocol import transform_fp4_packed_into


@dataclass(frozen=True)
class CircuitNode:
    node_id: str
    op: str
    inputs: tuple[str, ...] = ()
    params: dict[str, Any] | None = None


class CircuitError(ValueError):
    pass


class VirtualCircuit:
    """Validated acyclic circuit with deterministic byte-buffer semantics."""

    def __init__(self, nodes: list[CircuitNode]):
        if not nodes:
            raise CircuitError("circuit must contain at least one node")
        self.nodes = tuple(nodes)
        self.by_id: dict[str, CircuitNode] = {}
        for node in self.nodes:
            if not node.node_id or node.node_id in self.by_id:
                raise CircuitError(f"empty or duplicate node id: {node.node_id!r}")
            if node.op not in {"input", "identity", "fp4_transform", "xor"}:
                raise CircuitError(f"unsupported operation: {node.op}")
            self.by_id[node.node_id] = node
        self.order = self._topological_order()

    @classmethod
    def from_dict(cls, spec: dict[str, Any]) -> "VirtualCircuit":
        if spec.get("format") != "matrixflow-vic-v1":
            raise CircuitError("unsupported circuit format")
        raw_nodes = spec.get("nodes")
        if not isinstance(raw_nodes, list):
            raise CircuitError("nodes must be a list")
        nodes = []
        for raw in raw_nodes:
            if not isinstance(raw, dict):
                raise CircuitError("each node must be an object")
            nodes.append(CircuitNode(
                node_id=str(raw.get("id", "")),
                op=str(raw.get("op", "")),
                inputs=tuple(raw.get("inputs", ())),
                params=dict(raw.get("params", {})),
            ))
        return cls(nodes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "matrixflow-vic-v1",
            "nodes": [
                {"id": n.node_id, "op": n.op, "inputs": list(n.inputs),
                 "params": dict(n.params or {})}
                for n in self.nodes
            ],
        }

    def _topological_order(self) -> tuple[CircuitNode, ...]:
        pending = {n.node_id: n for n in self.nodes}
        complete: set[str] = set()
        ordered: list[CircuitNode] = []
        while pending:
            progressed = False
            for node_id, node in list(pending.items()):
                if any(source not in self.by_id for source in node.inputs):
                    missing = [s for s in node.inputs if s not in self.by_id]
                    raise CircuitError(f"{node_id}: unknown inputs {missing}")
                if all(source in complete for source in node.inputs):
                    if node.op == "input" and node.inputs:
                        raise CircuitError(f"{node_id}: input nodes cannot have inputs")
                    if node.op == "identity" and len(node.inputs) != 1:
                        raise CircuitError(f"{node_id}: identity needs one input")
                    if node.op == "fp4_transform" and len(node.inputs) != 1:
                        raise CircuitError(f"{node_id}: fp4_transform needs one input")
                    if node.op == "xor" and len(node.inputs) < 2:
                        raise CircuitError(f"{node_id}: xor needs at least two inputs")
                    ordered.append(node)
                    complete.add(node_id)
                    del pending[node_id]
                    progressed = True
            if not progressed:
                raise CircuitError("circuit contains a dependency cycle")
        return tuple(ordered)

    def execute(self, inputs: dict[str, bytes | bytearray | memoryview]) -> dict[str, bytes]:
        values: dict[str, bytes] = {}
        for node in self.order:
            params = node.params or {}
            if node.op == "input":
                if node.node_id not in inputs:
                    raise CircuitError(f"missing external input: {node.node_id}")
                values[node.node_id] = bytes(inputs[node.node_id])
            elif node.op == "identity":
                values[node.node_id] = values[node.inputs[0]]
            elif node.op == "xor":
                chunks = [values[source] for source in node.inputs]
                if len({len(chunk) for chunk in chunks}) != 1:
                    raise CircuitError(f"{node.node_id}: XOR inputs have different lengths")
                result = bytearray(chunks[0])
                for chunk in chunks[1:]:
                    for i, value in enumerate(chunk):
                        result[i] ^= value
                values[node.node_id] = bytes(result)
            elif node.op == "fp4_transform":
                source = values[node.inputs[0]]
                count = int(params["node_count"])
                worker_id = int(params.get("worker_id", 0))
                sequence = int(params.get("sequence", 0))
                required = (count + 1) // 2
                if len(source) != required:
                    raise CircuitError(f"{node.node_id}: packed FP4 input length mismatch")
                output = bytearray(required)
                transform_fp4_packed_into(bytearray(source), output, count, worker_id, sequence)
                values[node.node_id] = bytes(output)
        return values
