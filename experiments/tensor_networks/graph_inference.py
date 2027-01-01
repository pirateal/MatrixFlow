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


class IntermediateLimitExceeded(MemoryError):
    """Raised before a contraction would allocate an oversized intermediate."""

    def __init__(self, variable: str, estimated_elements: int, limit: int):
        self.variable = variable
        self.estimated_elements = estimated_elements
        self.limit = limit
        super().__init__(
            f"eliminating {variable!r} requires an intermediate with "
            f"{estimated_elements:,} elements; configured limit is {limit:,}"
        )


@dataclass(frozen=True)
class InferenceResult:
    count: int
    elimination_order: tuple[str, ...]
    steps: tuple[EliminationStep, ...]
    peak_intermediate_elements: int
    total_table_elements: int
    propagated_wires: int = 0

    @property
    def induced_width(self) -> int:
        """Maximum eliminated-variable neighbourhood size in the chosen order."""
        return max((len(step.input_scope) - 1 for step in self.steps), default=0)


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

def _propagate_boolean_constraints(
    netlist: dict, fixed_outputs: dict[str, int]
) -> dict[str, int] | None:
    """Propagate deterministic gate constraints backwards and forwards.

    Returns all wires forced by the requested outputs, or None if the
    requested output assignment is inconsistent with the circuit.
    """
    known = dict(fixed_outputs)
    changed = True
    while changed:
        changed = False

        def assign(name: str, value: int) -> bool:
            nonlocal changed
            if name in known:
                return known[name] == value
            known[name] = value
            changed = True
            return True

        for gate in reversed(netlist.get("gates", [])):
            op = str(gate["op"]).upper()
            inputs = list(gate["inputs"])
            values = [known.get(name) for name in inputs]

            if op == "COPY":
                output_names = list(gate["outputs"])
                for name in output_names:
                    if name in known and not assign(inputs[0], known[name]):
                        return None
                if inputs[0] in known:
                    for name in output_names:
                        if not assign(name, known[inputs[0]]):
                            return None
                continue

            output = str(gate["output"])
            out_value = known.get(output)
            left = values[0]
            right = values[1] if len(values) > 1 else None

            if op == "NOT":
                if out_value is not None and not assign(inputs[0], 1 - out_value):
                    return None
                if left is not None and not assign(output, 1 - left):
                    return None
                continue

            if op == "AND":
                if out_value == 1:
                    if not assign(inputs[0], 1) or not assign(inputs[1], 1):
                        return None
                elif out_value == 0:
                    if left == 1 and not assign(inputs[1], 0):
                        return None
                    if right == 1 and not assign(inputs[0], 0):
                        return None
                if left is not None and right is not None:
                    if not assign(output, left & right):
                        return None
                elif left == 0 or right == 0:
                    if not assign(output, 0):
                        return None
                continue

            if op == "OR":
                if out_value == 0:
                    if not assign(inputs[0], 0) or not assign(inputs[1], 0):
                        return None
                elif out_value == 1:
                    if left == 0 and not assign(inputs[1], 1):
                        return None
                    if right == 0 and not assign(inputs[0], 1):
                        return None
                if left is not None and right is not None:
                    if not assign(output, left | right):
                        return None
                elif left == 1 or right == 1:
                    if not assign(output, 1):
                        return None
                continue

            if op == "NAND":
                if out_value == 0:
                    if not assign(inputs[0], 1) or not assign(inputs[1], 1):
                        return None
                elif out_value == 1:
                    if left == 1 and not assign(inputs[1], 0):
                        return None
                    if right == 1 and not assign(inputs[0], 0):
                        return None
                if left is not None and right is not None:
                    if not assign(output, 1 ^ (left & right)):
                        return None
                elif left == 0 or right == 0:
                    if not assign(output, 1):
                        return None
                continue

            if op == "XOR":
                if out_value is not None:
                    if left is not None and not assign(inputs[1], out_value ^ left):
                        return None
                    if right is not None and not assign(inputs[0], out_value ^ right):
                        return None
                if left is not None and right is not None:
                    if not assign(output, left ^ right):
                        return None
                continue

            raise ValueError(f"unsupported Boolean gate: {op}")

    return known


def count_boolean_network_models(
    netlist: dict,
    output_values: dict[str, int] | None = None,
    *,
    max_intermediate_elements: int | None = 1 << 20,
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

    if max_intermediate_elements is not None and max_intermediate_elements < 1:
        raise ValueError("max_intermediate_elements must be positive or None")

    tensors = compile_boolean_circuit(netlist)
    known = _propagate_boolean_constraints(netlist, fixed)
    if known is None:
        return InferenceResult(
            count=0,
            elimination_order=(),
            steps=(),
            peak_intermediate_elements=0,
            total_table_elements=0,
            propagated_wires=0,
        )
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
    for name, value in known.items():
        updated = []
        for factor in factors:
            if name not in factor.variables:
                updated.append(factor)
                continue
            axis = factor.variables.index(name)
            variables = factor.variables[:axis] + factor.variables[axis + 1:]
            updated.append(_Factor(variables, np.asarray(np.take(factor.values, value, axis=axis), dtype=factor_dtype)))
        factors = updated

    all_variables = set(netlist.get("inputs", []))
    for tensor in tensors:
        all_variables.update(tensor.indices)
    remaining = set(all_variables) - set(known)
    adjacency = _build_primal_adjacency(factors, remaining)
    steps = []
    order = []
    peak = max((factor.values.size for factor in factors), default=1)
    total_elements = sum(factor.values.size for factor in factors)

    while remaining:
        variable = _min_fill_variable(adjacency, remaining)
        selected = [factor for factor in factors if variable in factor.variables]
        if not selected:
            # A declared but unconstrained Boolean input contributes a factor
            # of two when summed.
            remaining.remove(variable)
            _eliminate_from_adjacency(adjacency, variable, remaining)
            order.append(variable)
            factors.append(_Factor((), np.asarray(2, dtype=factor_dtype)))
            continue

        combined_scope = []
        for factor in selected:
            for name in factor.variables:
                if name not in combined_scope:
                    combined_scope.append(name)
        estimated_elements = 1 << len(combined_scope)
        if (
            max_intermediate_elements is not None
            and estimated_elements > max_intermediate_elements
        ):
            raise IntermediateLimitExceeded(
                variable, estimated_elements, max_intermediate_elements
            )

        combined = _factor_product(selected)
        axis = combined.variables.index(variable)
        output_variables = (
            combined.variables[:axis] + combined.variables[axis + 1:]
        )
        reduced = np.asarray(
            np.sum(combined.values, axis=axis, dtype=factor_dtype),
            dtype=factor_dtype,
        )
        factors = [factor for factor in factors if variable not in factor.variables]
        factors.append(_Factor(output_variables, reduced))
        remaining.remove(variable)
        _eliminate_from_adjacency(adjacency, variable, remaining)
        order.append(variable)
        peak = max(peak, combined.values.size, reduced.size)
        total_elements += combined.values.size + reduced.size
        steps.append(EliminationStep(
            variable=variable,
            input_scope=combined.variables,
            output_scope=output_variables,
            output_elements=reduced.size,
        ))

    final = _factor_product(factors)
    count = int(np.asarray(final.values, dtype=object).reshape(-1)[0])
    return InferenceResult(
        count=count,
        elimination_order=tuple(order),
        steps=tuple(steps),
        peak_intermediate_elements=peak,
        total_table_elements=total_elements,
        propagated_wires=len(known) - len(fixed),
    )
