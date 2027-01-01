"""Exact model counting for small deterministic Boolean circuit netlists."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from contraction_planner import execute_plan, greedy_plan
from mftn import Tensor
from mftn_compiler import compile_boolean_network
from network_ir import TensorNetwork


@dataclass(frozen=True)
class ModelCountResult:
    satisfying_assignments: int
    total_assignments: int
    selected_output: str
    expected_value: int
    peak_intermediate_elements: int
    estimated_multiply_adds: int

    @property
    def satisfiable(self) -> bool:
        return self.satisfying_assignments > 0

    @property
    def probability(self) -> float:
        return self.satisfying_assignments / self.total_assignments


def count_models(
    netlist: dict,
    output: str,
    *,
    expected_value: int = 1,
) -> ModelCountResult:
    """Count input assignments producing a selected Boolean output value.

    Primary inputs are summed with [1, 1] selector vectors. The selected output
    is fixed to expected_value; any other declared outputs are summed freely.
    This computes the count by tensor contraction without constructing the
    complete 2**n truth table. Scope is deterministic acyclic Boolean netlists,
    not arbitrary CNF/#SAT instances.
    """
    if expected_value not in (0, 1):
        raise ValueError("expected_value must be 0 or 1")
    inputs = list(netlist.get("inputs", []))
    outputs = list(netlist.get("outputs", []))
    if output not in outputs:
        raise ValueError(f"selected output {output!r} is not a declared output")
    if not inputs:
        raise ValueError("at least one primary input is required")

    network = compile_boolean_network(netlist)
    tensors = list(network.tensors)
    sum_vector = np.ones(2, dtype=np.int64)
    for wire in inputs:
        tensors.append(Tensor(sum_vector, (wire,)))
    for wire in outputs:
        selector = (
            np.array([1, 0], dtype=np.int64)
            if expected_value == 0
            else np.array([0, 1], dtype=np.int64)
        ) if wire == output else sum_vector
        tensors.append(Tensor(selector, (wire,)))

    # Every declared open leg has now received a selector; validate the
    # resulting closed network before selecting a contraction order.
    closed_network = TensorNetwork(tuple(tensors), ())
    tensors = list(closed_network.tensors)
    plan = greedy_plan(tensors)
    scalar = execute_plan(tensors, plan)
    if scalar.indices or scalar.data.ndim != 0:
        raise AssertionError("model-count contraction did not reduce to a scalar")
    count = int(scalar.data.item())
    total = 1 << len(inputs)
    if not 0 <= count <= total:
        raise AssertionError("model count is outside the input assignment range")
    return ModelCountResult(
        count,
        total,
        output,
        expected_value,
        plan.peak_intermediate_elements,
        plan.estimated_multiply_adds,
    )
