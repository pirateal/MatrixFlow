"""Trainable MatrixFlow cross-lattice neural layer.

The linear cross-lattice layer uses four parameter axes:
  row-cell bases [R, local_out, rank_out]
  input-cell bases [C, rank_in, local_in]
  cell coupling cores [R, C, rank_out, rank_in]

A token is first projected into input-cell latent states. Every row/column
lattice cell then exchanges a low-dimensional message. Messages are summed
along the input-cell axis and projected back into output features.

Optional nonlinear cell gates add sample-dependent interactions at each
lattice crossing. This is a trainable architecture for models/adapters; it is
not algebraically identical to a pretrained dense layer unless cell gating is
off and the parameters represent that dense layer's factorization.
"""
from __future__ import annotations
import math
import torch
from torch import nn
import torch.nn.functional as F


class MatrixFlowCrossLatticeLayer(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        tile_in: int = 128,
        tile_out: int = 64,
        rank_in: int = 8,
        rank_out: int = 8,
        nonlinear_cells: bool = False,
        bias: bool = True,
    ):
        super().__init__()
        if min(in_features, out_features, tile_in, tile_out, rank_in, rank_out) <= 0:
            raise ValueError("dimensions and ranks must be positive")
        if in_features % tile_in or out_features % tile_out:
            raise ValueError("feature dimensions must divide evenly into lattice tiles")
        if rank_in > tile_in or rank_out > tile_out:
            raise ValueError("latent ranks must not exceed their local tile dimensions")

        self.in_features = in_features
        self.out_features = out_features
        self.tile_in = tile_in
        self.tile_out = tile_out
        self.rank_in = rank_in
        self.rank_out = rank_out
        self.n_input_cells = in_features // tile_in
        self.n_output_cells = out_features // tile_out
        self.nonlinear_cells = nonlinear_cells

        self.row_bases = nn.Parameter(torch.empty(
            self.n_output_cells, tile_out, rank_out
        ))
        self.col_bases = nn.Parameter(torch.empty(
            self.n_input_cells, rank_in, tile_in
        ))
        self.cores = nn.Parameter(torch.empty(
            self.n_output_cells, self.n_input_cells, rank_out, rank_in
        ))
        self.cell_bias = nn.Parameter(torch.zeros(
            self.n_output_cells, self.n_input_cells, rank_out
        ))
        if nonlinear_cells:
            self.gate_slope = nn.Parameter(torch.ones(
                self.n_output_cells, self.n_input_cells, rank_out
            ))
            self.gate_bias = nn.Parameter(torch.zeros(
                self.n_output_cells, self.n_input_cells, rank_out
            ))
        else:
            self.register_parameter("gate_slope", None)
            self.register_parameter("gate_bias", None)
        self.output_bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        with torch.no_grad():
            for i in range(self.n_output_cells):
                nn.init.orthogonal_(self.row_bases[i])
            for j in range(self.n_input_cells):
                nn.init.orthogonal_(self.col_bases[j].T)
            nn.init.normal_(
                self.cores,
                mean=0.0,
                std=1.0 / math.sqrt(max(1, self.n_input_cells * self.rank_in)),
            )
            nn.init.zeros_(self.cell_bias)
            if self.output_bias is not None:
                nn.init.zeros_(self.output_bias)
            if self.nonlinear_cells:
                nn.init.ones_(self.gate_slope)
                nn.init.zeros_(self.gate_bias)

    @property
    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def dense_parameter_count(self) -> int:
        return self.in_features * self.out_features + (
            self.out_features if self.output_bias is not None else 0
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.shape[-1] != self.in_features:
            raise ValueError(
                f"expected final input dimension {self.in_features}, got {inputs.shape[-1]}"
            )
        original_shape = inputs.shape[:-1]
        x = inputs.reshape(-1, self.in_features)
        x_cells = x.reshape(-1, self.n_input_cells, self.tile_in)

        # First contraction: feature axes -> input-cell latent states.
        z = torch.einsum("bcj,cij->bci", x_cells, self.col_bases)

        # Second contraction: each (output-cell,input-cell) crossing emits
        # a low-dimensional message. Optional cell gates make this nonlinear.
        edge = torch.einsum("bci,rcoi->brco", z, self.cores)
        edge = edge + self.cell_bias.unsqueeze(0)
        if self.nonlinear_cells:
            gate = torch.sigmoid(
                edge * self.gate_slope.unsqueeze(0) + self.gate_bias.unsqueeze(0)
            )
            edge = F.silu(edge) * gate
        latent = edge.sum(dim=2)

        # Third contraction: output-cell latent states -> original feature axes.
        y_cells = torch.einsum("bro,rto->brt", latent, self.row_bases)
        output = y_cells.reshape(-1, self.out_features)
        if self.output_bias is not None:
            output = output + self.output_bias
        return output.reshape(*original_shape, self.out_features)

    @classmethod
    def from_decomposition(cls, lattice, dtype=torch.float32):
        """Create a trainable layer from a base-only offline decomposition."""
        if lattice.mode != "shared_lattice_base_only" or lattice.residual is not None:
            raise ValueError("from_decomposition requires a base-only lattice without residual")
        out_features, in_features = lattice.shape
        tile_out, tile_in = lattice.tile_shape
        rank_out, rank_in = lattice.ranks
        layer = cls(
            in_features=in_features,
            out_features=out_features,
            tile_in=tile_in,
            tile_out=tile_out,
            rank_in=rank_in,
            rank_out=rank_out,
            nonlinear_cells=False,
            bias=False,
        )
        with torch.no_grad():
            layer.row_bases.copy_(torch.stack(lattice.row_bases).to(dtype=dtype))
            layer.col_bases.copy_(torch.stack(lattice.col_bases).to(dtype=dtype))
            layer.cores.copy_(lattice.cores.to(dtype=dtype))
        return layer


class MatrixFlowCrossLatticeExpert(nn.Module):
    """Three cross-lattice projections with a SwiGLU-like expert junction."""
    def __init__(
        self,
        hidden_size: int = 2048,
        intermediate_size: int = 1024,
        tile_in: int = 128,
        tile_out: int = 64,
        rank: int = 8,
        nonlinear_cells: bool = False,
    ):
        super().__init__()
        self.gate_proj = MatrixFlowCrossLatticeLayer(
            hidden_size, intermediate_size, tile_in, tile_out, rank, rank,
            nonlinear_cells=nonlinear_cells,
        )
        self.up_proj = MatrixFlowCrossLatticeLayer(
            hidden_size, intermediate_size, tile_in, tile_out, rank, rank,
            nonlinear_cells=nonlinear_cells,
        )
        self.down_proj = MatrixFlowCrossLatticeLayer(
            intermediate_size, hidden_size, tile_in, tile_out, rank, rank,
            nonlinear_cells=nonlinear_cells,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(inputs)
        up = self.up_proj(inputs)
        return self.down_proj(F.silu(gate) * up)
