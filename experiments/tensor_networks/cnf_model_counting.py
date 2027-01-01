"""Exact CNF #SAT model counting through Boolean tensor-network contraction."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from contraction_planner import execute_plan, greedy_plan
from mftn import Tensor
from zh_primitives import spider
from network_ir import TensorNetwork


@dataclass(frozen=True)
class CNFModelCountResult:
    satisfying_assignments: int
    total_assignments: int
    variable_count: int
    clause_count: int
    peak_intermediate_elements: int
    estimated_multiply_adds: int

    @property
    def satisfiable(self) -> bool:
        return self.satisfying_assignments > 0


def compile_cnf_to_tensors(
    variable_count: int, clauses: list[list[int]]
) -> list[Tensor]:
    """Compile integer-literal CNF into clause factors and equality spiders.

    Positive literal k means x_k; negative -k means not x_k. Every variable
    occurrence receives its own clause leg, and one Z-spider per variable
    enforces equality across all its occurrences. Isolated variables produce
    a scalar factor of two, preserving their free assignment choices.
    """
    if variable_count < 0:
        raise ValueError("variable_count must be non-negative")

    occurrences: list[list[str]] = [[] for _ in range(variable_count)]
    clause_tensors = []
    for clause_number, clause in enumerate(clauses):
        literals = [int(literal) for literal in clause]
        if any(literal == 0 or abs(literal) > variable_count for literal in literals):
            raise ValueError("CNF literals must be non-zero and within variable range")
        indices = tuple(
            f"v{abs(literal)}_c{clause_number}_p{position}"
            for position, literal in enumerate(literals)
        )
        for literal, index in zip(literals, indices):
            occurrences[abs(literal) - 1].append(index)

        if not literals:
            data = np.asarray(0, dtype=np.int64)
        else:
            data = np.zeros((2,) * len(literals), dtype=np.int64)
            for assignment in product((0, 1), repeat=len(literals)):
                satisfied = any(
                    (bit == 1) if literal > 0 else (bit == 0)
                    for literal, bit in zip(literals, assignment)
                )
                if satisfied:
                    data[assignment] = 1
        clause_tensors.append(Tensor(data, indices))

    variable_tensors = []
    for variable_occurrences in occurrences:
        equality = spider("Z", tuple(variable_occurrences))
        variable_tensors.append(
            Tensor(np.asarray(equality.data, dtype=np.int64), equality.indices)
        )
    return clause_tensors + variable_tensors



def compile_cnf_network(
    variable_count: int, clauses: list[list[int]]
) -> TensorNetwork:
    """Compile CNF into a closed validated MFTN network."""
    return TensorNetwork(tuple(compile_cnf_to_tensors(variable_count, clauses)), ())


def count_cnf_models(
    variable_count: int, clauses: list[list[int]]
) -> CNFModelCountResult:
    """Return the exact number of satisfying assignments for a CNF formula."""
    network = compile_cnf_network(variable_count, clauses)
    tensors = list(network.tensors)
    total = 1 << variable_count
    if not tensors:
        return CNFModelCountResult(1, 1, 0, len(clauses), 1, 0)
    plan = greedy_plan(tensors)
    result = execute_plan(tensors, plan)
    if result.indices or result.data.ndim != 0:
        raise AssertionError("CNF tensor network did not contract to a scalar")
    count = int(result.data.item())
    if not 0 <= count <= total:
        raise AssertionError("CNF model count outside assignment range")
    return CNFModelCountResult(
        count,
        total,
        variable_count,
        len(clauses),
        plan.peak_intermediate_elements,
        plan.estimated_multiply_adds,
    )
