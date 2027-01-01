"""Contraction planning for small exact MatrixFlow tensor networks.

The greedy planner is a practical heuristic. The exact planner keeps a
Pareto frontier of (peak intermediate elements, estimated work) for every
subset: retaining only the lexicographically best subplan is not generally
valid because a parent contraction can mask a child's peak-memory difference.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import prod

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


@dataclass(frozen=True)
class TensorSpec:
    """Shape-only tensor metadata used during planning without data movement."""
    indices: tuple[str, ...]
    shape: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.indices) != len(self.shape):
            raise ValueError("tensor spec rank must equal number of indices")
        if len(set(self.indices)) != len(self.indices):
            raise ValueError("tensor spec indices must be unique")

    @property
    def dimensions(self) -> dict[str, int]:
        return dict(zip(self.indices, self.shape))

    @property
    def size(self) -> int:
        return prod(self.shape)


def _result_shape(left: Tensor | TensorSpec, right: Tensor | TensorSpec):
    shared = tuple(i for i in left.indices if i in right.indices)
    for idx in shared:
        if left.dimensions[idx] != right.dimensions[idx]:
            raise ValueError(f"dimension mismatch on index {idx!r}")
    dims = [left.dimensions[i] for i in left.indices if i not in shared]
    dims += [right.dimensions[i] for i in right.indices if i not in shared]
    result_elements = prod(dims)
    reduction = prod(left.dimensions[idx] for idx in shared)
    return shared, result_elements, result_elements * reduction


def _merge_spec(left: TensorSpec, right: TensorSpec) -> TensorSpec:
    shared = tuple(i for i in left.indices if i in right.indices)
    indices = tuple(i for i in left.indices if i not in shared) + tuple(
        i for i in right.indices if i not in shared
    )
    shape = tuple(left.dimensions[i] for i in left.indices if i not in shared) + tuple(
        right.dimensions[i] for i in right.indices if i not in shared
    )
    return TensorSpec(indices, shape)


def _validate_pairwise_indices(tensors: list[Tensor]) -> None:
    """Require each named bond to occur in at most two input tensors."""
    occurrences = {}
    for tensor in tensors:
        for index in tensor.indices:
            occurrences[index] = occurrences.get(index, 0) + 1
    repeated = [name for name, count in occurrences.items() if count > 2]
    if repeated:
        raise ValueError(
            "indices used by more than two tensors require explicit COPY/spider "
            f"nodes: {sorted(repeated)}"
        )


def greedy_plan(tensors: list[Tensor]) -> ContractionPlan:
    """Choose the pair with smallest result, preferring connected contractions."""
    if not tensors:
        raise ValueError("at least one tensor is required")
    _validate_pairwise_indices(tensors)
    active = [TensorSpec(t.indices, tuple(t.data.shape)) for t in tensors]
    steps: list[ContractionStep] = []
    peak = max(t.size for t in active)
    total_work = 0
    while len(active) > 1:
        candidates = []
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                shared, size, work = _result_shape(active[i], active[j])
                disconnected_penalty = 0 if shared else 1
                candidates.append((disconnected_penalty, size, work, i, j, shared))
        _, size, work, i, j, shared = min(candidates)
        result = _merge_spec(active[i], active[j])
        steps.append(ContractionStep(i, j, shared, size, work))
        total_work += work
        peak = max(peak, size)
        active = [t for k, t in enumerate(active) if k not in (i, j)]
        active.append(result)
    return ContractionPlan(tuple(steps), peak, total_work)


def optimal_plan(tensors: list[Tensor], *, max_tensors: int = 8) -> ContractionPlan:
    """Find the global lexicographic minimum (peak elements, total work).

    Subset DP stores every non-dominated (peak, work) state. This Pareto
    frontier is necessary: a later, larger intermediate can mask differences
    in a subplan's peak, making a locally lexicographically-best subplan
    globally suboptimal on total work. The search is exponential and intended
    as a small-network oracle, not a production planner.
    """
    if not tensors:
        raise ValueError("at least one tensor is required")
    _validate_pairwise_indices(tensors)
    if len(tensors) > max_tensors:
        raise ValueError(f"exact planner is limited to {max_tensors} tensors")

    count = len(tensors)
    specs = [TensorSpec(t.indices, tuple(t.data.shape)) for t in tensors]
    # A state is a contraction tree for one subset. Child-state references
    # preserve the exact Pareto choice during reconstruction.
    states: dict[int, list[dict]] = {}
    for i, tensor in enumerate(specs):
        states[1 << i] = [{
            "tensor": tensor,
            "peak": tensor.size,
            "work": 0,
            "split": None,
            "left_state": None,
            "right_state": None,
        }]

    for subset_size in range(2, count + 1):
        for mask in range(1, 1 << count):
            if mask.bit_count() != subset_size:
                continue
            candidates: list[dict] = []
            left_mask = (mask - 1) & mask
            while left_mask:
                right_mask = mask ^ left_mask
                if right_mask and left_mask < right_mask:
                    for left_state in states[left_mask]:
                        for right_state in states[right_mask]:
                            shared, size, work = _result_shape(
                                left_state["tensor"], right_state["tensor"]
                            )
                            merged = _merge_spec(
                                left_state["tensor"], right_state["tensor"]
                            )
                            candidates.append({
                                "tensor": merged,
                                "peak": max(left_state["peak"], right_state["peak"], size),
                                "work": left_state["work"] + right_state["work"] + work,
                                "split": (left_mask, right_mask),
                                "left_state": left_state,
                                "right_state": right_state,
                                "shared": shared,
                                "result_elements": size,
                                "step_work": work,
                            })
                left_mask = (left_mask - 1) & mask

            # Keep only non-dominated objective pairs. For equal pairs, retain
            # the first deterministic split encountered.
            frontier: list[dict] = []
            for candidate in sorted(
                candidates,
                key=lambda s: (s["peak"], s["work"], s["split"]),
            ):
                if any(
                    existing["peak"] <= candidate["peak"]
                    and existing["work"] <= candidate["work"]
                    for existing in frontier
                ):
                    continue
                frontier = [
                    existing for existing in frontier
                    if not (
                        candidate["peak"] <= existing["peak"]
                        and candidate["work"] <= existing["work"]
                    )
                ]
                frontier.append(candidate)
            states[mask] = frontier

    full_mask = (1 << count) - 1
    final_state = min(states[full_mask], key=lambda s: (s["peak"], s["work"]))

    active = [(1 << i, spec) for i, spec in enumerate(specs)]
    steps: list[ContractionStep] = []

    def emit(state: dict, mask: int) -> None:
        split = state["split"]
        if split is None:
            return
        left_mask, right_mask = split
        emit(state["left_state"], left_mask)
        emit(state["right_state"], right_mask)
        left_pos = next(i for i, (item_mask, _) in enumerate(active)
                        if item_mask == left_mask)
        right_pos = next(i for i, (item_mask, _) in enumerate(active)
                         if item_mask == right_mask)
        i, j = sorted((left_pos, right_pos))
        left_tensor, right_tensor = active[i][1], active[j][1]
        shared, size, work = _result_shape(left_tensor, right_tensor)
        merged = _merge_spec(left_tensor, right_tensor)
        steps.append(ContractionStep(i, j, shared, size, work))
        active[:] = [item for k, item in enumerate(active) if k not in (i, j)]
        active.append((mask, merged))

    emit(final_state, full_mask)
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
