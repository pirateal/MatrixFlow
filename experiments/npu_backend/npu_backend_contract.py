"""Vendor-neutral MatrixFlow accelerator capability and partition contract.

This module is a CPU-only planning prototype. It does not load a Qualcomm SDK,
execute an NPU kernel, or estimate real accelerator performance.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import FrozenSet, Iterable, Sequence


@dataclass(frozen=True)
class GraphNode:
    node_id: str
    operation: str
    dtype: str
    shape: tuple[int, ...]
    estimated_work: int = 0


@dataclass(frozen=True)
class BackendCapabilities:
    backend_id: str
    operations: FrozenSet[str]
    dtypes: FrozenSet[str]
    max_rank: int = 4
    max_elements: int = 1 << 24
    custom_operations: FrozenSet[str] = field(default_factory=frozenset)

    def supports(self, node: GraphNode, *, require_custom_registration: bool = False) -> bool:
        if not node.shape or any(dimension <= 0 for dimension in node.shape):
            return False
        elements = 1
        for dimension in node.shape:
            elements *= dimension
        custom_registered = (
            not require_custom_registration
            or not node.operation.startswith("matrixflow.")
            or node.operation in self.custom_operations
        )
        return custom_registered and (
            node.operation in self.operations
            and node.dtype in self.dtypes
            and len(node.shape) <= self.max_rank
            and elements <= self.max_elements
        )


@dataclass(frozen=True)
class Assignment:
    node_id: str
    backend_id: str
    reason: str


def plan_graph(
    nodes: Sequence[GraphNode],
    cpu: BackendCapabilities,
    accelerators: Iterable[BackendCapabilities] = (),
) -> list[Assignment]:
    """Conservatively assign each node; preserve graph order and node identity.

    Accelerator priority is caller-supplied. CPU is the mandatory correctness
    fallback. No conversion, transfer or latency cost is inferred here.
    """
    accelerator_list = tuple(accelerators)
    assignments: list[Assignment] = []
    seen: set[str] = set()

    for node in nodes:
        if not node.node_id or node.node_id in seen:
            raise ValueError(f"node_id must be non-empty and unique: {node.node_id!r}")
        seen.add(node.node_id)

        selected = next(
            (backend for backend in accelerator_list if backend.supports(node, require_custom_registration=True)),
            None,
        )
        if selected is not None:
            assignments.append(
                Assignment(node.node_id, selected.backend_id, "explicit capability match")
            )
        elif cpu.supports(node):
            assignments.append(
                Assignment(node.node_id, cpu.backend_id, "CPU reference/fallback")
            )
        else:
            raise ValueError(
                f"no backend supports node {node.node_id!r} "
                f"({node.operation}, {node.dtype}, {node.shape})"
            )
    return assignments


def matrixflow_reference_capabilities() -> BackendCapabilities:
    """Operations implemented by the current portable reference category."""
    return BackendCapabilities(
        backend_id="matrixflow-cpu-reference",
        operations=frozenset({
            "matrixflow.fp4.lut2",
            "matrixflow.fp4.bit_sliced_alu",
            "matrixflow.fp4.netlist",
            "tensor.matmul",
            "tensor.add",
            "tensor.relu",
            "tensor.reduce_sum",
        }),
        dtypes=frozenset({"bool", "u4_logic", "i8", "i32", "f32"}),
        max_rank=8,
        max_elements=1 << 30,
    )
