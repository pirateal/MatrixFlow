"""Validated named-index tensor-network intermediate representation."""
from __future__ import annotations

from dataclasses import dataclass

from mftn import Tensor


@dataclass(frozen=True)
class TensorNetwork:
    tensors: tuple[Tensor, ...]
    open_indices: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "tensors", tuple(self.tensors))
        object.__setattr__(self, "open_indices", tuple(self.open_indices))
        self.validate()

    def validate(self) -> None:
        if len(set(self.open_indices)) != len(self.open_indices):
            raise ValueError("open index names must be unique")
        occurrences: dict[str, int] = {}
        dimensions: dict[str, int] = {}
        for tensor in self.tensors:
            for index, dimension in tensor.dimensions.items():
                occurrences[index] = occurrences.get(index, 0) + 1
                if index in dimensions and dimensions[index] != dimension:
                    raise ValueError(f"dimension mismatch on network index {index!r}")
                dimensions[index] = dimension

        hyperedges = [name for name, count in occurrences.items() if count > 2]
        if hyperedges:
            raise ValueError(
                "indices appearing in more than two tensors require explicit "
                f"COPY/spider nodes: {sorted(hyperedges)}"
            )
        dangling = {name for name, count in occurrences.items() if count == 1}
        declared = set(self.open_indices)
        if dangling != declared:
            missing = sorted(dangling - declared)
            absent = sorted(declared - dangling)
            raise ValueError(
                f"open-index declaration mismatch; undeclared={missing}, "
                f"not-dangling={absent}"
            )

    @property
    def bond_indices(self) -> tuple[str, ...]:
        occurrences = {}
        order = []
        for tensor in self.tensors:
            for index in tensor.indices:
                if index not in occurrences:
                    order.append(index)
                    occurrences[index] = 0
                occurrences[index] += 1
        return tuple(index for index in order if occurrences[index] == 2)

    @property
    def dimensions(self) -> dict[str, int]:
        result = {}
        for tensor in self.tensors:
            result.update(tensor.dimensions)
        return result
