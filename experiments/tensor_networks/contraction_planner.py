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
                # Finish connected contractions before forming outer products
                # between disconnected components. This avoids growing a
                # Cartesian product while useful local reductions remain.
                disconnected_penalty = 0 if shared else 1
                candidates.append((disconnected_penalty, size, work, i, j, shared))
        _, size, work, i, j, shared = min(candidates)
        result = contract(active[i], active[j])
        steps.append(ContractionStep(i, j, shared, size, work))
        total_work += work
        peak = max(peak, size)
        active = [t for k, t in enumerate(active) if k not in (i, j)]
        active.append(result)
    return ContractionPlan(tuple(steps), peak, total_work)



def optimal_plan(tensors: list[Tensor], *, max_tensors: int = 8) -> ContractionPlan:
    """Exhaustively find the minimum-(peak elements, total work) pair order.

    This exact search is intended as a small-network oracle for validating
    heuristics. The search is exponential, so networks above max_tensors are
    rejected rather than silently launching an unbounded search.
    """
    if not tensors:
        raise ValueError("at least one tensor is required")
    if len(tensors) > max_tensors:
        raise ValueError(f"exact planner is limited to {max_tensors} tensors")

    initial_peak = max(t.data.size for t in tensors)
    memo = {}

    def signature(items):
        return tuple((item.indices, item.data.shape) for item in items)

    def solve(items):
        if len(items) == 1:
            return (initial_peak, 0, ())
        key = signature(items)
        if key in memo:
            return memo[key]
        best = None
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                shared, size, work = _result_shape(items[i], items[j])
                merged = contract(items[i], items[j])
                rest = [t for k, t in enumerate(items) if k not in (i, j)]
                rest.append(merged)
                tail_peak, tail_work, tail_steps = solve(rest)
                candidate = (
                    max(size, tail_peak),
                    work + tail_work,
                    (ContractionStep(i, j, shared, size, work),) + tail_steps,
                )
                score = candidate[:2]
                if best is None or score < best[:2]:
                    best = candidate
        memo[key] = best
        return best

    peak, work, steps = solve(list(tensors))
    return ContractionPlan(steps, peak, work)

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
