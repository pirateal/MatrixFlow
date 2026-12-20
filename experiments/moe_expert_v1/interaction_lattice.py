"""Low-rank interaction-aware selection for multidimensional MatrixFlow cells.

A small output-space sketch estimates each cell's contribution, including
reinforcement and cancellation with the other cells. A greedy residual update
selects cells that best preserve the projected full output. The selected cells
are then evaluated with the original weights.

This is an experimental selector, not a speed claim: sketch construction and
Python selection have costs, and a production kernel must fuse them.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch


@dataclass
class InteractionResult:
    output: torch.Tensor
    selected_cells: torch.Tensor
    sketch_residual_norm: torch.Tensor
    active_cell_count: int
    total_cell_count: int
    executed_macs: int
    dense_macs: int

    @property
    def mac_fraction(self) -> float:
        return self.executed_macs / max(self.dense_macs, 1)


class InteractionLattice:
    """Projection selector using low-rank sketches of cell interactions."""

    def __init__(self, weight: torch.Tensor, tile_in: int, sketch_dim: int = 16,
                 seed: int = 17, projection: torch.Tensor | None = None):
        if weight.ndim != 2 or not weight.is_floating_point():
            raise ValueError("weight must be a floating-point [out,in] matrix")
        if tile_in <= 0 or weight.shape[1] % tile_in:
            raise ValueError("tile_in must be positive and divide input features")
        if sketch_dim < 1:
            raise ValueError("sketch_dim must be positive")
        self.weight = weight
        self.tile_in = tile_in
        self.cells = weight.shape[1] // tile_in
        out_features = weight.shape[0]
        if projection is None:
            generator = torch.Generator(device="cpu").manual_seed(seed)
            p = torch.randn(sketch_dim, out_features, generator=generator)
            p = p / math.sqrt(sketch_dim)
        else:
            if projection.ndim != 2 or projection.shape[1] != out_features:
                raise ValueError("projection must have shape [sketch_dim,out_features]")
            if not projection.is_floating_point() or projection.shape[0] < 1:
                raise ValueError("projection must be a non-empty floating-point matrix")
            p = projection.detach().to(device="cpu", dtype=torch.float32)
            sketch_dim = p.shape[0]
        # [sketch_dim, cell, local_input], reusable for every token.
        projected = p.to(dtype=torch.float32) @ weight.detach().to(
            device="cpu", dtype=torch.float32)
        self.projected_cells = projected.reshape(sketch_dim, self.cells, tile_in)
        self.sketch_dim = sketch_dim

    def __call__(self, inputs: torch.Tensor, active_fraction: float = 0.5,
                 min_active: int = 1) -> InteractionResult:
        if inputs.ndim not in (1, 2) or not inputs.is_floating_point():
            raise ValueError("inputs must be floating-point [in] or [batch,in]")
        if inputs.shape[-1] != self.weight.shape[1]:
            raise ValueError("input feature dimension mismatch")
        if not 0 < active_fraction <= 1 or min_active < 1:
            raise ValueError("active_fraction must be in (0,1] and min_active >= 1")
        squeeze = inputs.ndim == 1
        x = inputs.unsqueeze(0) if squeeze else inputs
        k = min(self.cells, max(min_active, math.ceil(self.cells * active_fraction)))
        outputs, selected, residual_norms = [], [], []
        projected = self.projected_cells.to(device=x.device, dtype=torch.float32)
        for token in x:
            cells_x = token.reshape(self.cells, self.tile_in).to(torch.float32)
            # z[c] approximates P @ (W_c x_c); all pairwise cross terms
            # are represented by the shared sketch-space residual.
            z = torch.einsum("rct,ct->cr", projected, cells_x)
            residual = z.sum(dim=0)
            remaining = list(range(self.cells))
            chosen = []
            for _ in range(k):
                ids = torch.tensor(remaining, device=x.device, dtype=torch.long)
                candidates = z.index_select(0, ids)
                # Reduction in squared residual norm if this cell is retained.
                gains = 2.0 * (candidates @ residual) - candidates.square().sum(dim=1)
                best_pos = int(torch.argmax(gains).item())
                best = remaining.pop(best_pos)
                chosen.append(best)
                residual = residual - z[best]
            chosen_t = torch.tensor(sorted(chosen), device=x.device, dtype=torch.long)
            feature_ids = (chosen_t[:, None] * self.tile_in +
                           torch.arange(self.tile_in, device=x.device)).reshape(-1)
            outputs.append(self.weight.to(x.device).index_select(1, feature_ids) @
                           token.index_select(0, feature_ids))
            selected.append(chosen_t)
            residual_norms.append(torch.linalg.vector_norm(residual))
        out = torch.stack(outputs)
        if squeeze:
            out = out.squeeze(0)
        batch = x.shape[0]
        return InteractionResult(out, torch.stack(selected), torch.stack(residual_norms),
            k, self.cells, batch*self.weight.shape[0]*k*self.tile_in,
            batch*self.weight.shape[0]*self.weight.shape[1])
