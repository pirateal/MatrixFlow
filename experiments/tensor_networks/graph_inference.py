"""Exact variable elimination for general pairwise Boolean tensor networks.

The backend keeps factors local and sums variables as soon as their last
neighbouring factors have been combined. A min-fill / estimated-table-size
heuristic selects the elimination order. This supports reconvergent DAGs and
explicit COPY fan-out without constructing a dense global truth tensor.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import prod

import numpy as np

from mftn_compiler import compile_boolean_circuit


@dataclass(frozen=True)
class EliminationStep:
    variable: str
    input_scope: tuple[str, ...]
    output_scope: tuple[str, ...]
    output_elements: int


@dataclass(frozen=True)
class InferenceResult:
    count: int
    elimination_order: tuple[str, ...]
    steps: tuple[EliminationStep, ...]
    peak_intermediate_elements: int
    total_table_elements: int


@dataclass
class _Factor:
    variables: tuple[str, ...]
    values: np.ndarray


def _factor_product_reference(factors: list[_Factor]) -> _Factor:
    """Explicit indexed product retained as a correctness oracle."""
    if not factors:
        return _Factor((), np.asarray(1, dtype=object))
    variables = []
    for factor in factors:
        for name in factor.variables:
            if name not in variables:
                variables.append(name)
    shape = (2,) * len(variables)
    result = np.empty(shape, dtype=object)
    positions = {name: axis for axis, name in enumerate(variables)}
    for assignment in np.ndindex(shape):
        value = 1
        for factor in factors:
            key = tuple(assignment[positions[name]] for name in factor.variables)
            value *= factor.values[key]
        result[assignment] = value
    return _Factor(tuple(variables), result)


def _factor_product(factors: list[_Factor]) -> _Factor:
    """Multiply local factors with NumPy's indexed C-level einsum kernel."""
    if not factors:
        return _Factor((), np.asarray(1, dtype=object))
    variables = []
    scalar = 1
    non_scalar = []
    for factor in factors:
        if not factor.variables:
            scalar *= int(np.asarray(factor.values).reshape(-1)[0])
            continue
        non_scalar.append(factor)
        for name in factor.variables:
            if name not in variables:
                variables.append(name)
    if not non_scalar:
        return _Factor((), np.asarray(scalar, dtype=factors[0].values.dtype))
    # NumPy einsum exposes 52 labels and a bounded number of operands.
    labels = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if len(variables) > len(labels) or len(non_scalar) > len(labels):
        combined = _factor_product_reference(non_scalar)
        combined.values = combined.values * scalar
        return combined
    label_for = {name: labels[i] for i, name in enumerate(variables)}
    operands = [factor.values for factor in non_scalar]
    inputs = [
        "".join(label_for[name] for name in factor.variables)
        for factor in non_scalar
    ]
    expression = ",".join(inputs) + "->" + "".join(
        label_for[name] for name in variables
    )
    result = np.einsum(expression, *operands, optimize=False)
    if scalar != 1:
        result = result * np.asarray(scalar, dtype=result.dtype)
    return _Factor(tuple(variables), np.asarray(result))

def _build_primal_adjacency(
    factors: list[_Factor], variables: set[str]
) -> dict[str, set[str]]:
    """Build the primal graph once; elimination updates it incrementally."""
    adjacency = {name: set() for name in variables}
    for factor in factors:
        scope = [name for name in factor.variables if name in variables]
        for i, left in enumerate(scope):
            adjacency[left].update(scope[:i])
            adjacency[left].update(scope[i + 1:])
    return adjacency


def _min_fill_variable(
    adjacency: dict[str, set[str]], candidates: set[str]
) -> str:
    def score(name):
        neighbours = adjacency[name] & candidates
        missing_edges = 0
        ordered = sorted(neighbours)
        for i, left in enumerate(ordered):
            for right in ordered[i + 1:]:
                if right not in adjacency[left]:
                    missing_edges += 1
        table_elements = 1 << (len(neighbours) + 1)
        return (missing_edges, table_elements, name)

    return min(candidates, key=score)


def _eliminate_from_adjacency(
    adjacency: dict[str, set[str]], variable: str, remaining: set[str]
) -> None:
    """Fill the eliminated variable's neighbourhood, then remove it."""
    neighbours = sorted(adjacency[variable] & remaining)
    for i, left in enumerate(neighbours):
        for right in neighbours[i + 1:]:
            adjacency[left].add(right)
            adjacency[right].add(left)
        adjacency[left].discard(variable)
    adjacency[variable].clear()

def count_boolean_network_models(
    netlist: dict,
    output_values: dict[str, int] | None = None,
) -> InferenceResult:
    """Count all primary-input assignments yielding selected output values.

    Unspecified outputs are marginalized (summed), not fixed. Output values
    must refer to declared outputs. Counts use Python arbitrary-precision ints.
    """
    output_names = tuple(netlist.get("outputs", []))
    fixed = {} if output_values is None else dict(output_values)
    if not set(fixed).issubset(output_names):
        raise ValueError("output_values contains a wire not declared as an output")
    if any(value not in (0, 1) for value in fixed.values()):
        raise ValueError("output values must be Boolean")

    tensors = compile_boolean_circuit(netlist)
    # For at most 63 primary inputs, every partial count is <= 2^63,
    # so uint64 arithmetic is exact. Larger networks retain Python integers.
    input_count = len(netlist.get("inputs", []))
    factor_dtype = np.uint64 if input_count <= 63 else object
    factors = [
        _Factor(tuple(tensor.indices), np.asarray(tensor.data, dtype=factor_dtype))
        for tensor in tensors
    ]

    # Restrict observed outputs by slicing their factor axes, removing the
    # fixed variables from the remaining network.
    for name, value in fixed.items():
        updated = []
        for factor in factors:
            if name not in factor.variables:
                updated.append(factor)
                continue
            axis = factor.variables.index(name)
            variables = factor.variables[:axis] + factor.variables[axis + 1:]
            updated.append(_Factor(variables, np.take(factor.values, value, axis=axis)))
        factors = updated

    all_variables = set(netlist.get("inputs", []))
    for tensor in tensors:
        all_variables.update(tensor.indices)
    remaining = set(all_variables) - set(fixed)

    # Index factors by ID and maintain variable -> factor adjacency. The
    # previous implementation scanned every factor at every elimination,
    # adding O(number_of_variables * number_of_factors) Python work.
    factors_by_id = {i: factor for i, factor in enumerate(factors)}
    next_factor_id = len(factors_by_id)
    variable_to_factors = {name: set() for name in remaining}
    for factor_id, factor in factors_by_id.items():
        for name in factor.variables:
            if name in variable_to_factors:
                variable_to_factors[name].add(factor_id)

    adjacency = _build_primal_adjacency(factors, remaining)
    steps = []
    order = []
    scalar_multiplier = 1
    peak = max((factor.values.size for factor in factors), default=1)
    total_elements = sum(factor.values.size for factor in factors)

    while remaining:
        variable = _min_fill_variable(adjacency, remaining)
        selected_ids = sorted(variable_to_factors[variable])
        if not selected_ids:
            # A declared but unconstrained Boolean input contributes factor 2.
            scalar_multiplier *= 2
            remaining.remove(variable)
            _eliminate_from_adjacency(adjacency, variable, remaining)
            order.append(variable)
            continue

        selected = [factors_by_id[factor_id] for factor_id in selected_ids]
        combined = _factor_product(selected)
        axis = combined.variables.index(variable)
        output_variables = (
            combined.variables[:axis] + combined.variables[axis + 1:]
        )
        reduced = np.asarray(
            np.sum(combined.values, axis=axis, dtype=factor_dtype),
            dtype=factor_dtype,
        )
        peak = max(peak, combined.values.size, reduced.size)
        total_elements += combined.values.size + reduced.size

        # Remove consumed factors from both indexes.
        for factor_id in selected_ids:
            old_factor = factors_by_id.pop(factor_id)
            for name in old_factor.variables:
                if name in variable_to_factors:
                    variable_to_factors[name].discard(factor_id)

        remaining.remove(variable)
        _eliminate_from_adjacency(adjacency, variable, remaining)
        order.append(variable)
        steps.append(EliminationStep(
            variable=variable,
            input_scope=combined.variables,
            output_scope=output_variables,
            output_elements=reduced.size,
        ))

        if output_variables:
            new_id = next_factor_id
            next_factor_id += 1
            new_factor = _Factor(output_variables, reduced)
            factors_by_id[new_id] = new_factor
            for name in output_variables:
                if name in variable_to_factors:
                    variable_to_factors[name].add(new_id)
        else:
            # Scalar components are independent of all remaining variables.
            scalar_multiplier *= int(reduced.reshape(-1)[0])

    final = _factor_product(list(factors_by_id.values()))
    count = int(np.asarray(final.values, dtype=object).reshape(-1)[0])
    count *= scalar_multiplier
    return InferenceResult(
        count=count,
        elimination_order=tuple(order),
        steps=tuple(steps),
        peak_intermediate_elements=peak,
        total_table_elements=total_elements,
    )
