"""Joint output marginals for exact Boolean tensor-network inference.

Unlike conditioning and rerunning variable elimination for every output
assignment, this path keeps all requested output wires open and eliminates
only internal and primary-input variables. The final small table contains
the exact joint count for every output bit pattern.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Mapping

import numpy as np

from graph_inference import (
    IntermediateLimitExceeded,
    _Factor,
    _build_primal_adjacency,
    _eliminate_from_adjacency,
    _factor_product,
    _min_fill_variable,
)
from mftn_compiler import compile_boolean_circuit


@dataclass(frozen=True)
class OutputDistribution:
    output_names: tuple[str, ...]
    counts: Mapping[tuple[int, ...], int]
    elimination_order: tuple[str, ...]
    induced_width: int
    peak_intermediate_elements: int
    total_table_elements: int

    @property
    def total_models(self) -> int:
        return sum(self.counts.values())


def count_boolean_network_output_distribution(
    netlist: dict,
    *,
    max_intermediate_elements: int | None = 1 << 20,
) -> OutputDistribution:
    """Return exact counts for every joint assignment of declared outputs.

    All primary inputs are free Boolean variables. Output variables are
    retained as open legs; every other wire is summed out exactly once.
    The output table itself is subject to the same allocation limit.
    """
    if max_intermediate_elements is not None and max_intermediate_elements < 1:
        raise ValueError("max_intermediate_elements must be positive or None")

    output_names = tuple(netlist.get("outputs", []))
    if len(set(output_names)) != len(output_names):
        raise ValueError("output wire names must be unique")

    tensors = compile_boolean_circuit(netlist)
    input_names = tuple(netlist.get("inputs", []))
    input_count = len(input_names)
    dtype = np.uint64 if input_count <= 63 else object
    factors = [
        _Factor(tuple(tensor.indices), np.asarray(tensor.data, dtype=dtype))
        for tensor in tensors
    ]

    all_variables = set(input_names)
    for tensor in tensors:
        all_variables.update(tensor.indices)
    retained = set(output_names)
    remaining = all_variables - retained
    adjacency = _build_primal_adjacency(factors, remaining)

    order: list[str] = []
    peak = max((factor.values.size for factor in factors), default=1)
    total_elements = sum(factor.values.size for factor in factors)
    steps_width: list[int] = []

    while remaining:
        variable = _min_fill_variable(adjacency, remaining)
        selected = [factor for factor in factors if variable in factor.variables]
        if not selected:
            # A free input that does not affect any output doubles every
            # output count. Preserve it as an exact scalar multiplicity.
            factors.append(_Factor((), np.asarray(2, dtype=dtype)))
            remaining.remove(variable)
            _eliminate_from_adjacency(adjacency, variable, remaining)
            order.append(variable)
            continue

        scope: list[str] = []
        for factor in selected:
            for name in factor.variables:
                if name not in scope:
                    scope.append(name)
        required = 1 << len(scope)
        if max_intermediate_elements is not None and required > max_intermediate_elements:
            raise IntermediateLimitExceeded(variable, required, max_intermediate_elements)

        combined = _factor_product(selected)
        axis = combined.variables.index(variable)
        reduced_scope = combined.variables[:axis] + combined.variables[axis + 1:]
        reduced = np.asarray(np.sum(combined.values, axis=axis, dtype=dtype), dtype=dtype)
        factors = [factor for factor in factors if variable not in factor.variables]
        factors.append(_Factor(reduced_scope, reduced))

        peak = max(peak, combined.values.size, reduced.size)
        total_elements += combined.values.size + reduced.size
        steps_width.append(len(scope) - 1)
        remaining.remove(variable)
        _eliminate_from_adjacency(adjacency, variable, remaining)
        order.append(variable)

    final = _factor_product(factors)
    missing = retained - set(final.variables)
    if missing:
        raise AssertionError(f"output variables disappeared during elimination: {sorted(missing)}")

    if output_names:
        permutation = tuple(final.variables.index(name) for name in output_names)
        values = np.transpose(final.values, axes=permutation)
    else:
        values = np.asarray(final.values).reshape(())

    output_shape = (2,) * len(output_names)
    if max_intermediate_elements is not None and (1 << len(output_names)) > max_intermediate_elements:
        raise IntermediateLimitExceeded(
            "<joint-output-table>", 1 << len(output_names), max_intermediate_elements
        )

    counts = {}
    for assignment in product((0, 1), repeat=len(output_names)):
        counts[assignment] = int(values[assignment] if output_names else values)

    return OutputDistribution(
        output_names=output_names,
        counts=counts,
        elimination_order=tuple(order),
        induced_width=max(steps_width, default=0),
        peak_intermediate_elements=max(peak, int(np.size(values))),
        total_table_elements=total_elements + int(np.size(values)),
    )
