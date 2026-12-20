"""Weight-aware token-adaptive lattice selection.

Precomputes a Frobenius-energy descriptor for every input cell of a fixed
projection. At runtime, each token's cell score is activation_energy times
weight_cell_energy. This is a cheap importance proxy, not an exact output
contribution and not a guarantee of lower wall-clock latency.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch

@dataclass
class WeightAwareResult:
    output: torch.Tensor
    selected_cells: torch.Tensor
    scores: torch.Tensor
    active_cell_count: int
    total_cell_count: int
    executed_macs: int
    dense_macs: int

    @property
    def mac_fraction(self) -> float:
        return self.executed_macs / max(self.dense_macs, 1)


class WeightAwareLattice:
    """Projection with static per-cell weight-energy metadata."""
    def __init__(self, weight: torch.Tensor, tile_in: int):
        if weight.ndim != 2 or not weight.is_floating_point():
            raise ValueError("weight must be a floating-point [out,in] matrix")
        if tile_in <= 0 or weight.shape[1] % tile_in:
            raise ValueError("tile_in must be positive and divide input features")
        self.weight = weight
        self.tile_in = tile_in
        self.cells = weight.shape[1] // tile_in
        # [cell] sum over output rows and local input features.
        self.weight_energy = weight.reshape(weight.shape[0], self.cells, tile_in).square().sum((0, 2))

    def __call__(self, inputs: torch.Tensor, active_fraction: float = 0.5,
                 min_active: int = 1) -> WeightAwareResult:
        if inputs.ndim not in (1, 2) or not inputs.is_floating_point():
            raise ValueError("inputs must be floating-point [in] or [batch,in]")
        if inputs.shape[-1] != self.weight.shape[1]:
            raise ValueError("input feature dimension mismatch")
        if not 0 < active_fraction <= 1 or min_active < 1:
            raise ValueError("active_fraction must be in (0,1] and min_active >= 1")
        squeeze = inputs.ndim == 1
        x = inputs.unsqueeze(0) if squeeze else inputs
        k = min(self.cells, max(min_active, math.ceil(self.cells * active_fraction)))
        outputs, selected, all_scores = [], [], []
        for token in x:
            activation_energy = token.reshape(self.cells, self.tile_in).square().sum(1)
            scores = activation_energy * self.weight_energy.to(token.device)
            chosen = torch.argsort(scores, descending=True, stable=True)[:k]
            chosen = torch.sort(chosen).values
            ids = (chosen[:, None] * self.tile_in +
                   torch.arange(self.tile_in, device=token.device)).reshape(-1)
            outputs.append(self.weight.index_select(1, ids) @ token.index_select(0, ids))
            selected.append(chosen)
            all_scores.append(scores)
        out = torch.stack(outputs)
        if squeeze:
            out = out.squeeze(0)
        batch = x.shape[0]
        return WeightAwareResult(out, torch.stack(selected), torch.stack(all_scores), k,
            self.cells, batch*self.weight.shape[0]*k*self.tile_in,
            batch*self.weight.shape[0]*self.weight.shape[1])
