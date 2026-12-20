"""Token-adaptive input-cell execution for MatrixFlow lattice projections."""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch

@dataclass
class AdaptiveLatticeResult:
    output: torch.Tensor
    selected_cells: torch.Tensor
    active_cell_count: int
    total_cell_count: int
    executed_macs: int
    dense_macs: int

    @property
    def mac_fraction(self) -> float:
        return self.executed_macs / max(self.dense_macs, 1)


def adaptive_lattice_matmul(weight: torch.Tensor, inputs: torch.Tensor,
                            tile_in: int, active_fraction: float = 0.5,
                            min_active: int = 1) -> AdaptiveLatticeResult:
    """Select each token's highest-energy input cells and skip the rest."""
    if weight.ndim != 2 or inputs.ndim not in (1, 2):
        raise ValueError("weight must be [out,in], inputs [in] or [batch,in]")
    if not weight.is_floating_point() or not inputs.is_floating_point():
        raise ValueError("weight and inputs must be floating point")
    out_features, in_features = weight.shape
    if inputs.shape[-1] != in_features:
        raise ValueError("input feature dimension mismatch")
    if tile_in <= 0 or in_features % tile_in:
        raise ValueError("tile_in must be positive and divide input features")
    if not 0 < active_fraction <= 1:
        raise ValueError("active_fraction must be in (0,1]")
    if min_active < 1:
        raise ValueError("min_active must be at least one")
    squeeze = inputs.ndim == 1
    x = inputs.unsqueeze(0) if squeeze else inputs
    cells = in_features // tile_in
    k = min(cells, max(min_active, math.ceil(cells * active_fraction)))
    outputs, selections = [], []
    for token in x:
        energy = token.reshape(cells, tile_in).square().sum(dim=1)
        chosen = torch.argsort(energy, descending=True, stable=True)[:k]
        chosen = torch.sort(chosen).values
        ids = (chosen[:, None] * tile_in + torch.arange(tile_in, device=token.device)).reshape(-1)
        outputs.append(weight.index_select(1, ids) @ token.index_select(0, ids))
        selections.append(chosen)
    output = torch.stack(outputs)
    if squeeze:
        output = output.squeeze(0)
    batch = x.shape[0]
    return AdaptiveLatticeResult(output, torch.stack(selections), k, cells,
        batch*out_features*k*tile_in, batch*out_features*in_features)
