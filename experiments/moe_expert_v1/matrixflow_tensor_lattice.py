"""MatrixFlow 4D cross-lattice projection, CPU reference implementation.

A dense matrix W is viewed as W[row_cell, col_cell, local_row, local_col].
Each row cell has a shared local output basis A_i, each column cell has a
shared local input basis B_j, and each lattice cell stores a small coupling
core C_ij:

    W[i,j] ~= A_i @ C_ij @ B_j

A packed signed-INT4 residual can be added to preserve information outside
the shared-basis subspace. This is an offline weight transform plus an
online contraction reference; it is not a claim of CPU speedup.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List
import torch

@dataclass
class TensorLatticeWeights:
    mode: str
    row_bases: List[torch.Tensor]
    col_bases: List[torch.Tensor]
    cores: torch.Tensor
    residual: object
    shape: tuple[int, int]
    tile_shape: tuple[int, int]
    ranks: tuple[int, int]
    base_relative_error: float
    selected_relative_error: float
    int4_baseline_relative_error: float
    base_storage_bytes: int
    residual_storage_bytes: int

    @property
    def storage_nbytes(self) -> int:
        return self.base_storage_bytes + self.residual_storage_bytes


def _svd_left_basis(matrix: torch.Tensor, rank: int, seed: int = 0) -> torch.Tensor:
    """Deterministic randomized range finder for a small leading subspace."""
    rows, cols = matrix.shape
    if rank >= min(rows, cols):
        u, _, _ = torch.linalg.svd(matrix, full_matrices=False)
        return u[:, :rank].contiguous()
    sketch_rank = min(min(rows, cols), rank + min(8, max(2, rank)))
    generator = torch.Generator(device="cpu").manual_seed(
        1729 + rows * 31 + cols * 7 + rank + seed * 104729
    )
    omega = torch.randn(cols, sketch_rank, generator=generator, dtype=matrix.dtype)
    q, _ = torch.linalg.qr(matrix @ omega, mode="reduced")
    # Power iterations sharpen the dominant subspace without a full SVD.
    for _ in range(2):
        z, _ = torch.linalg.qr(matrix.T @ q, mode="reduced")
        q, _ = torch.linalg.qr(matrix @ z, mode="reduced")
    small = q.T @ matrix
    u_small, _, _ = torch.linalg.svd(small, full_matrices=False)
    return (q @ u_small[:, :rank]).contiguous()


def _svd_right_basis(matrix: torch.Tensor, rank: int, seed: int = 0) -> torch.Tensor:
    return _svd_left_basis(matrix.T.contiguous(), rank, seed=seed).T.contiguous()


def _relative_error(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    den = torch.linalg.vector_norm(reference).clamp_min(1e-12)
    return float((torch.linalg.vector_norm(reference - candidate) / den).item())


def _tensor_bytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def tensor_lattice_decompose(
    weight: torch.Tensor,
    tile_rows: int = 64,
    tile_cols: int = 128,
    rank_out: int = 8,
    rank_in: int = 8,
    alternating_passes: int = 2,
    residual_group_size: int = 128,
    base_only_tolerance: float = 0.01,
    min_hybrid_error_improvement: float = 0.10,
    max_storage_fraction_of_fp16: float = 0.75,
) -> TensorLatticeWeights:
    """Build and select a shared-basis lattice representation for W.

    Selection is measured, not assumed:
      1. Use shared bases alone when their reconstruction error is low.
      2. Otherwise try shared bases + a groupwise signed-INT4 residual.
      3. Keep the hybrid only if it improves over plain INT4 by the requested
         margin and stays below the configured fraction of FP16 storage.
      4. Otherwise fall back to the known packed-INT4 representation.

    All factor fitting is CPU FP32 SVD. Stored bases and cores are FP16.
    """
    if weight.ndim != 2 or not weight.is_floating_point():
        raise ValueError("weight must be a floating-point rank-2 [out, in] tensor")
    out_features, in_features = weight.shape
    if tile_rows <= 0 or tile_cols <= 0:
        raise ValueError("tile dimensions must be positive")
    if out_features % tile_rows or in_features % tile_cols:
        raise ValueError("matrix dimensions must be divisible by tile dimensions")
    if not (1 <= rank_out <= tile_rows and 1 <= rank_in <= tile_cols):
        raise ValueError("ranks must fit within their local tile dimensions")
    if alternating_passes < 0:
        raise ValueError("alternating_passes cannot be negative")
    if not 0.0 <= base_only_tolerance < 1.0:
        raise ValueError("base_only_tolerance must be in [0, 1)")
    if not 0.0 <= min_hybrid_error_improvement < 1.0:
        raise ValueError("min_hybrid_error_improvement must be in [0, 1)")
    if not 0.0 < max_storage_fraction_of_fp16 <= 1.0:
        raise ValueError("max_storage_fraction_of_fp16 must be in (0, 1]")

    from matrixflow_int4 import pack_signed_int4, dequantize

    w = weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
    n_row_cells = out_features // tile_rows
    n_col_cells = in_features // tile_cols
    blocks = [
        [w[i*tile_rows:(i+1)*tile_rows, j*tile_cols:(j+1)*tile_cols]
         for j in range(n_col_cells)]
        for i in range(n_row_cells)
    ]

    # Initial local bases are extracted along the two outer lattice axes.
    row_bases = []
    for i in range(n_row_cells):
        row_bases.append(_svd_left_basis(torch.cat(blocks[i], dim=1), rank_out, seed=i + 1))

    col_bases = []
    for j in range(n_col_cells):
        vertical = torch.cat([blocks[i][j] for i in range(n_row_cells)], dim=0)
        col_bases.append(_svd_right_basis(vertical, rank_in, seed=j + 101))

    # Alternating subspace refinement shares information across each lattice axis.
    for pass_index in range(alternating_passes):
        row_bases = [
            _svd_left_basis(
                torch.cat([blocks[i][j] @ col_bases[j].T
                           for j in range(n_col_cells)], dim=1),
                rank_out, seed=1000 + pass_index * 100 + i,
            )
            for i in range(n_row_cells)
        ]
        col_bases = [
            _svd_right_basis(
                torch.cat([row_bases[i].T @ blocks[i][j]
                           for i in range(n_row_cells)], dim=0),
                rank_in, seed=2000 + pass_index * 100 + j,
            )
            for j in range(n_col_cells)
        ]

    stored_rows = [b.to(torch.float16).contiguous() for b in row_bases]
    stored_cols = [b.to(torch.float16).contiguous() for b in col_bases]
    core_rows = []
    reconstructed_rows = []
    for i in range(n_row_cells):
        core_row, recon_row = [], []
        for j in range(n_col_cells):
            core = (row_bases[i].T @ blocks[i][j] @ col_bases[j].T)
            core16 = core.to(torch.float16).contiguous()
            core_row.append(core16)
            recon_row.append(stored_rows[i].float() @ core16.float() @ stored_cols[j].float())
        core_rows.append(torch.stack(core_row, dim=0))
        reconstructed_rows.append(torch.cat(recon_row, dim=1))
    cores = torch.stack(core_rows, dim=0).contiguous()
    base_reconstruction = torch.cat(reconstructed_rows, dim=0)
    base_error = _relative_error(w, base_reconstruction)

    base_bytes = sum(_tensor_bytes(t) for t in stored_rows + stored_cols)
    base_bytes += _tensor_bytes(cores)
    dense_fp16_bytes = w.numel() * 2

    # Always compute a plain INT4 control: adaptive selection must earn its cost.
    int4_control = pack_signed_int4(w, group_size=residual_group_size)
    int4_reconstruction = dequantize(int4_control)
    int4_error = _relative_error(w, int4_reconstruction)

    empty_cores = torch.empty((0, 0, 0, 0), dtype=torch.float16)
    if base_error <= base_only_tolerance and base_bytes < int4_control.storage_nbytes:
        return TensorLatticeWeights(
            mode="shared_lattice_base_only", row_bases=stored_rows,
            col_bases=stored_cols, cores=cores, residual=None,
            shape=(out_features, in_features), tile_shape=(tile_rows, tile_cols),
            ranks=(rank_out, rank_in), base_relative_error=base_error,
            selected_relative_error=base_error,
            int4_baseline_relative_error=int4_error,
            base_storage_bytes=base_bytes, residual_storage_bytes=0,
        )

    residual_matrix = w - base_reconstruction
    residual_q4 = pack_signed_int4(residual_matrix, group_size=residual_group_size)
    hybrid_reconstruction = base_reconstruction + dequantize(residual_q4)
    hybrid_error = _relative_error(w, hybrid_reconstruction)
    hybrid_bytes = base_bytes + residual_q4.storage_nbytes
    meets_storage_budget = hybrid_bytes <= dense_fp16_bytes * max_storage_fraction_of_fp16
    meets_quality_gain = hybrid_error <= int4_error * (1.0 - min_hybrid_error_improvement)

    if meets_storage_budget and meets_quality_gain:
        return TensorLatticeWeights(
            mode="shared_lattice_plus_int4_residual", row_bases=stored_rows,
            col_bases=stored_cols, cores=cores, residual=residual_q4,
            shape=(out_features, in_features), tile_shape=(tile_rows, tile_cols),
            ranks=(rank_out, rank_in), base_relative_error=base_error,
            selected_relative_error=hybrid_error,
            int4_baseline_relative_error=int4_error,
            base_storage_bytes=base_bytes,
            residual_storage_bytes=residual_q4.storage_nbytes,
        )

    # Unstructured layers should not pay for a lattice that does not help.
    return TensorLatticeWeights(
        mode="int4_fallback", row_bases=[], col_bases=[], cores=empty_cores,
        residual=int4_control, shape=(out_features, in_features),
        tile_shape=(tile_rows, tile_cols), ranks=(rank_out, rank_in),
        base_relative_error=base_error,
        selected_relative_error=int4_error,
        int4_baseline_relative_error=int4_error,
        base_storage_bytes=0, residual_storage_bytes=int4_control.storage_nbytes,
    )


def _apply_lattice_base(inputs: torch.Tensor, lattice: TensorLatticeWeights) -> torch.Tensor:
    tile_rows, tile_cols = lattice.tile_shape
    n_col_cells = lattice.shape[1] // tile_cols
    x = inputs.to(device="cpu", dtype=torch.float32).contiguous()
    input_latents = []
    for j in range(n_col_cells):
        xj = x[:, j*tile_cols:(j+1)*tile_cols]
        input_latents.append(xj @ lattice.col_bases[j].float().T)
    z = torch.stack(input_latents, dim=1)  # [batch, input_cells, rank_in]

    output_cells = []
    for i, row_basis in enumerate(lattice.row_bases):
        # Sum all input-cell interactions into the row-cell latent vector.
        latent = torch.einsum("bji,joi->bo", z, lattice.cores[i].float())
        output_cells.append(latent @ row_basis.float().T)
    return torch.cat(output_cells, dim=1)


def tensor_lattice_linear(inputs: torch.Tensor, lattice: TensorLatticeWeights) -> torch.Tensor:
    """Apply a lattice projection to [in] or [batch, in] CPU activations."""
    if not isinstance(inputs, torch.Tensor):
        raise TypeError("inputs must be a torch.Tensor")
    squeeze = inputs.ndim == 1
    if squeeze:
        inputs = inputs.unsqueeze(0)
    if inputs.ndim != 2 or inputs.shape[-1] != lattice.shape[1]:
        raise ValueError("inputs must have shape [in] or [batch, in_features]")
    x = inputs.to(device="cpu", dtype=torch.float32).contiguous()

    if lattice.mode == "int4_fallback":
        from matrixflow_int4 import packed_int4_linear_groupwise
        result = packed_int4_linear_groupwise(x, lattice.residual)
    else:
        result = _apply_lattice_base(x, lattice)
        if lattice.residual is not None:
            from matrixflow_int4 import packed_int4_linear_groupwise
            result += packed_int4_linear_groupwise(x, lattice.residual)
    return result.squeeze(0) if squeeze else result


def tensor_lattice_expert_forward(
    inputs: torch.Tensor,
    gate_weights: TensorLatticeWeights,
    up_weights: TensorLatticeWeights,
    down_weights: TensorLatticeWeights,
) -> torch.Tensor:
    """CPU reference for a gated expert MLP: down(SiLU(gate(x)) * up(x))."""
    import torch.nn.functional as F
    gate = tensor_lattice_linear(inputs, gate_weights)
    up = tensor_lattice_linear(inputs, up_weights)
    hidden = F.silu(gate) * up
    return tensor_lattice_linear(hidden, down_weights)


def tensor_lattice_reconstruct(lattice: TensorLatticeWeights, include_residual: bool = True):
    """Reconstruct dense weights for diagnostics only; not used in the compute path."""
    if lattice.mode == "int4_fallback":
        from matrixflow_int4 import dequantize
        return dequantize(lattice.residual)
    reconstructed_rows = []
    for i, row_basis in enumerate(lattice.row_bases):
        reconstructed_rows.append(torch.cat([
            row_basis.float() @ lattice.cores[i, j].float() @ lattice.col_bases[j].float()
            for j in range(len(lattice.col_bases))
        ], dim=1))
    base = torch.cat(reconstructed_rows, dim=0)
    if include_residual and lattice.residual is not None:
        from matrixflow_int4 import dequantize
        base += dequantize(lattice.residual)
    return base


def lattice_storage_report(lattice: TensorLatticeWeights, reference: torch.Tensor) -> dict:
    source_bytes = reference.numel() * reference.element_size()
    source_fp16_bytes = reference.numel() * 2
    return {
        "mode": lattice.mode,
        "shape": list(lattice.shape),
        "tile_shape": list(lattice.tile_shape),
        "ranks": list(lattice.ranks),
        "base_relative_error": lattice.base_relative_error,
        "selected_relative_error": lattice.selected_relative_error,
        "plain_int4_relative_error": lattice.int4_baseline_relative_error,
        "base_storage_bytes": lattice.base_storage_bytes,
        "residual_storage_bytes": lattice.residual_storage_bytes,
        "total_storage_bytes": lattice.storage_nbytes,
        "reference_storage_bytes": source_bytes,
        "reference_fp16_storage_bytes": source_fp16_bytes,
        "storage_ratio_vs_reference": source_bytes / max(lattice.storage_nbytes, 1),
        "storage_ratio_vs_fp16": source_fp16_bytes / max(lattice.storage_nbytes, 1),
    }
