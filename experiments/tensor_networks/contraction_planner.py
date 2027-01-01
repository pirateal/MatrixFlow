"""Contraction planning for small exact MatrixFlow tensor networks.

The planner is intentionally transparent: greedy pair selection minimizes the
estimated number of elements in the resulting intermediate tensor. It reports
an estimate, not measured hardware performance.
"""
from __future__ import annotations

from dataclasses import dataclass

from mftn import Tensor, contract


@dataclass(frozen=True)
class ContractionStep:
    left: int
    right: int
    shared_indices: tuple[str, ...]
    result_elements: int
    estimated_multiply_adds: int


@dataclass(frozen=True)
class ContractionPlan:
    steps: tuple[ContractionStep, ...]
    peak_intermediate_elements: int
    estimated_multiply_adds: int


def _result_shape(left: Tensor, right: Tensor):
    shared = tuple(i for i in left.indices if i in right.indices)
    for idx in shared:
        if left.dimensions[idx] != right.dimensions[idx]:
            raise ValueError(f"dimension mismatch on index {idx!r}")
    dims = [left.dimensions[i] for i in left.indices if i not in shared]
    dims += [right.dimensions[i] for i in right.indices if i not in shared]
    result_elements = 1
    for dim in dims:
        result_elements *= dim
    reduction = 1
    for idx in shared:
        reduction *= left.dimensions[idx]
    return shared, result_elements, result_elements * reduction


def greedy_plan(tensors: list[Tensor]) -> ContractionPlan:
    """Choose the pair with the smallest result tensor, then lowest work."""
    if not tensors:
        raise ValueError("at least one tensor is required")
    active = list(tensors)
    steps: list[ContractionStep] = []
    peak = max(t.data.size for t in active)
    total_work = 0
    while len(active) > 1:
        candidates = []
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                shared, size, work = _result_shape(active[i], active[j])
                candidates.append((size, work, i, j, shared))
        size, work, i, j, shared = min(candidates)
        result = contract(active[i], active[j])
        steps.append(ContractionStep(i, j, shared, size, work))
        total_work += work
        peak = max(peak, size)
        active = [t for k, t in enumerate(active) if k not in (i, j)]
        active.append(result)
    return ContractionPlan(tuple(steps), peak, total_work)


def execute_plan(tensors: list[Tensor], plan: ContractionPlan) -> Tensor:
    """Execute the selected deterministic pair sequence on fresh tensors."""
    active = list(tensors)
    for step in plan.steps:
        if step.left >= len(active) or step.right >= len(active) or step.left == step.right:
            raise ValueError("invalid contraction plan")
        result = contract(active[step.left], active[step.right])
        active = [t for k, t in enumerate(active) if k not in (step.left, step.right)]
        active.append(result)
    if len(active) != 1:
        raise ValueError("plan does not fully contract the network")
    return active[0]
