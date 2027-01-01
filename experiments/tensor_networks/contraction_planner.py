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
    """Find the lexicographically minimum (peak elements, total work) plan.

    Uses subset dynamic programming rather than enumerating every pairwise
    contraction sequence. This remains exponential (O(3**n)) and is intended
    as a small-network oracle, not a production planner.
    """
    if not tensors:
        raise ValueError("at least one tensor is required")
    if len(tensors) > max_tensors:
        raise ValueError(f"exact planner is limited to {max_tensors} tensors")

    count = len(tensors)
    # Each subset stores its canonical contracted tensor, best objective, and
    # the two smaller subsets selected for its final contraction.
    states = {}
    for i, tensor in enumerate(tensors):
        mask = 1 << i
        states[mask] = {
            "tensor": tensor,
            "peak": tensor.data.size,
            "work": 0,
            "split": None,
        }

    for subset_size in range(2, count + 1):
        for mask in range(1, 1 << count):
            if mask.bit_count() != subset_size:
                continue
            best = None
            left_mask = (mask - 1) & mask
            while left_mask:
                right_mask = mask ^ left_mask
                if right_mask and left_mask < right_mask:
                    left_state = states[left_mask]
                    right_state = states[right_mask]
                    shared, size, work = _result_shape(
                        left_state["tensor"], right_state["tensor"]
                    )
                    merged = contract(left_state["tensor"], right_state["tensor"])
                    peak = max(left_state["peak"], right_state["peak"], size)
                    total_work = left_state["work"] + right_state["work"] + work
                    score = (peak, total_work, left_mask, right_mask)
                    if best is None or score < best["score"]:
                        best = {
                            "tensor": merged,
                            "peak": peak,
                            "work": total_work,
                            "split": (left_mask, right_mask),
                            "score": score,
                        }
                left_mask = (left_mask - 1) & mask
            states[mask] = best

    full_mask = (1 << count) - 1
    final_state = states[full_mask]

    # Reconstruct a valid sequence using the same active-list convention as
    # execute_plan. The chosen tree is independent of the temporary list order.
    active = [(1 << i, tensor) for i, tensor in enumerate(tensors)]
    steps: list[ContractionStep] = []

    def emit(mask: int) -> None:
        split = states[mask]["split"]
        if split is None:
            return
        left_mask, right_mask = split
        emit(left_mask)
        emit(right_mask)
        left_pos = next(i for i, (item_mask, _) in enumerate(active)
                        if item_mask == left_mask)
        right_pos = next(i for i, (item_mask, _) in enumerate(active)
                         if item_mask == right_mask)
        i, j = sorted((left_pos, right_pos))
        left_tensor, right_tensor = active[i][1], active[j][1]
        shared, size, work = _result_shape(left_tensor, right_tensor)
        merged = contract(left_tensor, right_tensor)
        steps.append(ContractionStep(i, j, shared, size, work))
        active[:] = [
            item for k, item in enumerate(active) if k not in (i, j)
        ]
        active.append((mask, merged))

    emit(full_mask)
    return ContractionPlan(tuple(steps), final_state["peak"], final_state["work"])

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
