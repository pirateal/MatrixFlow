"""Trainable 5D MatrixFlow neural bank for top-k MoE expert projections.

The expert dimension owns separate interaction cores while the two lattice
bases are shared by all experts. Thus each token's input-axis projection is
computed once and reused by all selected gate/up experts. For down projection,
each expert has its own intermediate activation, so shared bases remain common
but latent inputs are computed per selected expert.

This is a trainable architecture research module, not an exact conversion of
pretrained dense weights and not yet a fused CUDA implementation.
"""
from __future__ import annotations
import math
import torch
from torch import nn
import torch.nn.functional as F


class MatrixFlowCrossLatticeMoEBank(nn.Module):
    """Expert bank with shared row/column bases and per-expert cell cores."""
    def __init__(
        self,
        num_experts: int,
        in_features: int,
        out_features: int,
        tile_in: int = 128,
        tile_out: int = 64,
        rank_in: int = 8,
        rank_out: int = 8,
        nonlinear_cells: bool = False,
        expert_bias: bool = False,
    ):
        super().__init__()
        values = (num_experts, in_features, out_features, tile_in, tile_out, rank_in, rank_out)
        if min(values) <= 0:
            raise ValueError("dimensions and ranks must be positive")
        if in_features % tile_in or out_features % tile_out:
            raise ValueError("feature dimensions must divide evenly into lattice tiles")
        if rank_in > tile_in or rank_out > tile_out:
            raise ValueError("latent ranks must not exceed tile dimensions")

        self.num_experts = num_experts
        self.in_features = in_features
        self.out_features = out_features
        self.tile_in = tile_in
        self.tile_out = tile_out
        self.rank_in = rank_in
        self.rank_out = rank_out
        self.n_input_cells = in_features // tile_in
        self.n_output_cells = out_features // tile_out
        self.nonlinear_cells = nonlinear_cells

        self.row_bases = nn.Parameter(torch.empty(self.n_output_cells, tile_out, rank_out))
        self.col_bases = nn.Parameter(torch.empty(self.n_input_cells, rank_in, tile_in))
        self.cores = nn.Parameter(torch.empty(
            num_experts, self.n_output_cells, self.n_input_cells, rank_out, rank_in
        ))
        self.cell_bias = nn.Parameter(torch.zeros(
            num_experts, self.n_output_cells, self.n_input_cells, rank_out
        ))
        if nonlinear_cells:
            self.gate_slope = nn.Parameter(torch.ones(
                num_experts, self.n_output_cells, self.n_input_cells, rank_out
            ))
            self.gate_bias = nn.Parameter(torch.zeros(
                num_experts, self.n_output_cells, self.n_input_cells, rank_out
            ))
        else:
            self.register_parameter("gate_slope", None)
            self.register_parameter("gate_bias", None)
        self.expert_bias = (
            nn.Parameter(torch.zeros(num_experts, out_features)) if expert_bias else None
        )
        self.reset_parameters()

    def reset_parameters(self):
        with torch.no_grad():
            for row in self.row_bases:
                nn.init.orthogonal_(row)
            for col in self.col_bases:
                nn.init.orthogonal_(col.T)
            nn.init.normal_(
                self.cores,
                mean=0.0,
                std=1.0 / math.sqrt(max(1, self.n_input_cells * self.rank_in)),
            )
            nn.init.zeros_(self.cell_bias)
            if self.nonlinear_cells:
                nn.init.ones_(self.gate_slope)
                nn.init.zeros_(self.gate_bias)
            if self.expert_bias is not None:
                nn.init.zeros_(self.expert_bias)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    @property
    def dense_parameter_count(self) -> int:
        dense = self.num_experts * self.in_features * self.out_features
        if self.expert_bias is not None:
            dense += self.num_experts * self.out_features
        return dense

    def _validate_indices(self, indices: torch.Tensor, batch: int) -> None:
        if indices.ndim not in (1, 2):
            raise ValueError("expert_indices must be [top_k] or [batch, top_k]")
        if indices.ndim == 1:
            if indices.numel() < 1:
                raise ValueError("at least one expert must be selected")
        elif indices.shape[0] != batch or indices.shape[1] < 1:
            raise ValueError("2D expert_indices must have shape [batch, top_k]")
        if torch.any(indices < 0) or torch.any(indices >= self.num_experts):
            raise IndexError("expert index outside MoE bank")

    def _expand_selected(self, indices: torch.Tensor, batch: int):
        cores = self.cores.index_select(0, indices) if indices.ndim == 1 else self.cores[indices]
        bias = self.cell_bias.index_select(0, indices) if indices.ndim == 1 else self.cell_bias[indices]
        if indices.ndim == 1:
            bias = bias.unsqueeze(0)
        if self.nonlinear_cells:
            slope = self.gate_slope.index_select(0, indices) if indices.ndim == 1 else self.gate_slope[indices]
            gate_bias = self.gate_bias.index_select(0, indices) if indices.ndim == 1 else self.gate_bias[indices]
            if indices.ndim == 1:
                slope, gate_bias = slope.unsqueeze(0), gate_bias.unsqueeze(0)
        else:
            slope = gate_bias = None
        return cores, bias, slope, gate_bias

    def forward(self, inputs: torch.Tensor, expert_indices, routing_weights=None):
        """Project token batches/sequences through shared top-k expert banks.

        Inputs are [..., in_features]. Expert indices may be [top_k],
        [..., top_k], or [flattened_tokens, top_k].
        """
        if inputs.shape[-1] != self.in_features:
            raise ValueError("input feature width does not match MoE lattice bank")
        original_shape = tuple(inputs.shape[:-1])
        x = inputs.reshape(-1, self.in_features)
        batch = x.shape[0]
        indices = torch.as_tensor(expert_indices, dtype=torch.long, device=x.device)
        if indices.ndim > 1 and tuple(indices.shape[:-1]) == original_shape:
            indices = indices.reshape(batch, -1)
        elif indices.ndim == 2 and indices.shape[0] == batch:
            pass
        self._validate_indices(indices, batch)

        x_cells = x.reshape(batch, self.n_input_cells, self.tile_in)
        z = torch.einsum("bcj,cij->bci", x_cells, self.col_bases)
        selected_cores, selected_bias, slope, gate_bias = self._expand_selected(indices, batch)

        if indices.ndim == 1:
            edge = torch.einsum("bci,krcoi->bkrco", z, selected_cores)
        else:
            edge = torch.einsum("bci,bkrcoi->bkrco", z, selected_cores)
        edge = edge + selected_bias
        if self.nonlinear_cells:
            edge = F.silu(edge) * torch.sigmoid(edge * slope + gate_bias)
        latent = edge.sum(dim=3)
        output_cells = torch.einsum("bkro,rto->bkrt", latent, self.row_bases)
        output = output_cells.reshape(batch, indices.shape[-1], self.out_features)

        if self.expert_bias is not None:
            selected_bias_out = (
                self.expert_bias.index_select(0, indices)
                if indices.ndim == 1 else self.expert_bias[indices]
            )
            if indices.ndim == 1:
                selected_bias_out = selected_bias_out.unsqueeze(0)
            output = output + selected_bias_out

        if routing_weights is not None:
            weights = torch.as_tensor(
                routing_weights, dtype=output.dtype, device=output.device
            )
            if weights.ndim > 1 and tuple(weights.shape[:-1]) == original_shape:
                weights = weights.reshape(batch, -1)
            if weights.ndim == 1:
                if weights.numel() != indices.shape[-1]:
                    raise ValueError("routing_weights length must match top_k")
                weights = weights.view(1, -1, 1)
            elif weights.ndim == 2 and tuple(weights.shape) == (batch, indices.shape[-1]):
                weights = weights.unsqueeze(-1)
            else:
                raise ValueError("routing_weights must be [top_k] or [...,top_k]")
            return (output * weights).sum(dim=1).reshape(*original_shape, self.out_features)

        if not original_shape:
            return output.squeeze(0)
        return output.reshape(*original_shape, indices.shape[-1], self.out_features)

    def forward_per_expert(self, inputs: torch.Tensor, expert_indices) -> torch.Tensor:
        """Project [...,top_k,in_features] inputs for expert-specific activations."""
        if inputs.ndim < 2 or inputs.shape[-1] != self.in_features:
            raise ValueError("per-expert inputs must have shape [...,top_k,in_features]")
        leading_shape = tuple(inputs.shape[:-2])
        top_k = inputs.shape[-2]
        batch = 1
        for dimension in leading_shape:
            batch *= dimension
        x = inputs.reshape(batch, top_k, self.in_features)
        indices = torch.as_tensor(expert_indices, dtype=torch.long, device=inputs.device)
        if indices.ndim == 1:
            if indices.numel() != top_k:
                raise ValueError("expert_indices length must match top_k")
            indices = indices.view(1, -1).expand(batch, -1)
        elif tuple(indices.shape[:-1]) == leading_shape:
            indices = indices.reshape(batch, -1)
        if tuple(indices.shape) != (batch, top_k):
            raise ValueError("expert_indices must be [top_k] or [...,top_k]")
        if torch.any(indices < 0) or torch.any(indices >= self.num_experts):
            raise IndexError("expert index outside MoE bank")

        x_cells = x.reshape(batch, top_k, self.n_input_cells, self.tile_in)
        z = torch.einsum("bkcj,cij->bkci", x_cells, self.col_bases)
        cores = self.cores[indices]
        edge = torch.einsum("bkci,bkrcoi->bkrco", z, cores)
        edge = edge + self.cell_bias[indices]
        if self.nonlinear_cells:
            edge = F.silu(edge) * torch.sigmoid(
                edge * self.gate_slope[indices] + self.gate_bias[indices]
            )
        latent = edge.sum(dim=3)
        y_cells = torch.einsum("bkro,rto->bkrt", latent, self.row_bases)
        output = y_cells.reshape(batch, top_k, self.out_features)
        if self.expert_bias is not None:
            output = output + self.expert_bias[indices]
        return output.reshape(*leading_shape, top_k, self.out_features)



class MatrixFlowCrossLatticeMoEBlock(nn.Module):
    """Trainable gate/up/down expert bank with expert-aware nonlinear junction."""
    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        tile_in: int = 128,
        tile_out: int = 64,
        rank: int = 8,
        nonlinear_cells: bool = False,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = MatrixFlowCrossLatticeMoEBank(
            num_experts, hidden_size, intermediate_size,
            tile_in, tile_out, rank, rank, nonlinear_cells,
        )
        self.up_proj = MatrixFlowCrossLatticeMoEBank(
            num_experts, hidden_size, intermediate_size,
            tile_in, tile_out, rank, rank, nonlinear_cells,
        )
        self.down_proj = MatrixFlowCrossLatticeMoEBank(
            num_experts, intermediate_size, hidden_size,
            tile_in, tile_out, rank, rank, nonlinear_cells,
        )

    def forward(self, inputs, expert_indices, routing_weights=None):
        original_shape = tuple(inputs.shape[:-1])
        gate = self.gate_proj(inputs, expert_indices)
        up = self.up_proj(inputs, expert_indices)
        hidden = F.silu(gate) * up
        down = self.down_proj.forward_per_expert(hidden, expert_indices)
        if routing_weights is None:
            return down
        weights = torch.as_tensor(
            routing_weights, dtype=down.dtype, device=down.device
        )
        top_k = down.shape[-2]
        batch = down.numel() // (top_k * self.hidden_size)
        if weights.ndim > 1 and tuple(weights.shape[:-1]) == original_shape:
            weights = weights.reshape(batch, -1)
        if weights.ndim == 1:
            if weights.numel() != top_k:
                raise ValueError("routing_weights length must match top_k")
            weights = weights.view(*([1] * len(original_shape)), top_k, 1)
        elif weights.ndim == 2 and weights.shape == (batch, top_k):
            weights = weights.reshape(*original_shape, top_k, 1)
        else:
            raise ValueError("routing_weights must be [top_k] or [...,top_k]")
        return (down * weights).sum(dim=-2)
