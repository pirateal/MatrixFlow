"""CPU reference for a 5D cross-expert shared-basis MatrixFlow lattice.

Weight-bank geometry:
    W[expert, output_cell, input_cell, local_output, local_input]

Bases are shared across the expert dimension; each expert owns only its cell
cores. The input-axis projection is consequently computed once per token and
reused by each selected expert. Optional signed-INT4 residuals preserve detail
outside the shared subspace. This is an offline representation and CPU
correctness reference, not yet a fused GPU implementation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import torch


@dataclass
class MultiExpertLatticeWeights:
    mode: str
    row_bases: list[torch.Tensor]
    col_bases: list[torch.Tensor]
    cores: torch.Tensor
    residual: object
    shape: tuple[int, int, int]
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


def _top_eigenvectors(covariance: torch.Tensor, rank: int) -> torch.Tensor:
    covariance = (covariance + covariance.T) * 0.5
    _, vectors = torch.linalg.eigh(covariance)
    return vectors[:, -rank:].contiguous()


def _relative_error(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    denominator = torch.linalg.vector_norm(reference).clamp_min(1e-12)
    return float((torch.linalg.vector_norm(reference - candidate) / denominator).item())


def _bytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def _expert_residual_view(packed_weights, expert_index: int, out_features: int):
    from matrixflow_int4 import PackedInt4Weights
    start = expert_index * out_features
    end = start + out_features
    return PackedInt4Weights(
        packed=packed_weights.packed[start:end],
        scales=packed_weights.scales[start:end],
        shape=(out_features, packed_weights.shape[1]),
        group_size=packed_weights.group_size,
        original_dtype=packed_weights.original_dtype,
    )


def decompose_expert_bank(
    weights: torch.Tensor,
    tile_out: int = 64,
    tile_in: int = 128,
    rank_out: int = 8,
    rank_in: int = 8,
    alternating_passes: int = 2,
    residual_group_size: int = 128,
    base_only_tolerance: float = 0.01,
    min_hybrid_error_improvement: float = 0.10,
    max_storage_fraction_of_fp16: float = 0.75,
    retain_lattice_base_for_calibration: bool = False,
) -> MultiExpertLatticeWeights:
    """Fit shared bases across weights shaped [experts, out_features, in_features]."""
    if weights.ndim != 3 or not weights.is_floating_point():
        raise ValueError("weights must be floating-point [experts, out, in]")
    experts, out_features, in_features = weights.shape
    if min(experts, out_features, in_features) <= 0:
        raise ValueError("expert bank dimensions must be positive")
    if tile_out <= 0 or tile_in <= 0:
        raise ValueError("tile dimensions must be positive")
    if out_features % tile_out or in_features % tile_in:
        raise ValueError("matrix dimensions must divide evenly into tile dimensions")
    if not (1 <= rank_out <= tile_out and 1 <= rank_in <= tile_in):
        raise ValueError("latent ranks must fit within tile dimensions")
    if alternating_passes < 0:
        raise ValueError("alternating_passes cannot be negative")
    if residual_group_size <= 0 or in_features % residual_group_size:
        raise ValueError("in_features must be divisible by residual_group_size")
    if not 0 <= base_only_tolerance < 1:
        raise ValueError("base_only_tolerance must be in [0, 1)")
    if not 0 <= min_hybrid_error_improvement < 1:
        raise ValueError("min_hybrid_error_improvement must be in [0, 1)")
    if not 0 < max_storage_fraction_of_fp16 <= 1:
        raise ValueError("max_storage_fraction_of_fp16 must be in (0, 1]")

    from matrixflow_int4 import pack_signed_int4, dequantize

    w = weights.detach().to(device="cpu", dtype=torch.float32).contiguous()
    n_rows, n_cols = out_features // tile_out, in_features // tile_in

    def tile(e: int, r: int, c: int) -> torch.Tensor:
        return w[e, r*tile_out:(r+1)*tile_out, c*tile_in:(c+1)*tile_in]

    # Initial shared bases aggregate covariance from every expert.
    row_bases = []
    for r in range(n_rows):
        covariance = torch.zeros(tile_out, tile_out)
        for e in range(experts):
            for c in range(n_cols):
                local = tile(e, r, c)
                covariance += local @ local.T
        row_bases.append(_top_eigenvectors(covariance, rank_out))

    col_bases = []
    for c in range(n_cols):
        covariance = torch.zeros(tile_in, tile_in)
        for e in range(experts):
            for r in range(n_rows):
                local = tile(e, r, c)
                covariance += local.T @ local
        col_bases.append(_top_eigenvectors(covariance, rank_in).T.contiguous())

    # Alternating refinement optimises the two shared axes jointly.
    for _ in range(alternating_passes):
        next_rows = []
        for r in range(n_rows):
            covariance = torch.zeros(tile_out, tile_out)
            for e in range(experts):
                for c in range(n_cols):
                    projected = tile(e, r, c) @ col_bases[c].T
                    covariance += projected @ projected.T
            next_rows.append(_top_eigenvectors(covariance, rank_out))
        row_bases = next_rows

        next_cols = []
        for c in range(n_cols):
            covariance = torch.zeros(tile_in, tile_in)
            for e in range(experts):
                for r in range(n_rows):
                    projected = row_bases[r].T @ tile(e, r, c)
                    covariance += projected.T @ projected
            next_cols.append(_top_eigenvectors(covariance, rank_in).T.contiguous())
        col_bases = next_cols

    row16 = [basis.to(torch.float16).contiguous() for basis in row_bases]
    col16 = [basis.to(torch.float16).contiguous() for basis in col_bases]
    core_bank = torch.empty(
        experts, n_rows, n_cols, rank_out, rank_in, dtype=torch.float16
    )
    base_reconstruction = torch.empty_like(w)
    for e in range(experts):
        for r in range(n_rows):
            for c in range(n_cols):
                core = row_bases[r].T @ tile(e, r, c) @ col_bases[c].T
                core16 = core.to(torch.float16).contiguous()
                core_bank[e, r, c] = core16
                base_reconstruction[
                    e, r*tile_out:(r+1)*tile_out,
                    c*tile_in:(c+1)*tile_in,
                ] = row16[r].float() @ core16.float() @ col16[c].float()

    base_error = _relative_error(w, base_reconstruction)
    base_bytes = sum(_bytes(t) for t in row16 + col16) + _bytes(core_bank)
    dense_fp16_bytes = w.numel() * 2
    flattened = w.reshape(experts * out_features, in_features)
    int4_control = pack_signed_int4(flattened, group_size=residual_group_size)
    int4_error = _relative_error(flattened, dequantize(int4_control))

    if base_error <= base_only_tolerance and base_bytes < int4_control.storage_nbytes:
        return MultiExpertLatticeWeights(
            "shared_expert_lattice_base_only", row16, col16, core_bank, None,
            (experts, out_features, in_features), (tile_out, tile_in),
            (rank_out, rank_in), base_error, base_error, int4_error,
            base_bytes, 0,
        )

    residual = pack_signed_int4(
        (w - base_reconstruction).reshape(experts * out_features, in_features),
        group_size=residual_group_size,
    )
    hybrid = base_reconstruction + dequantize(residual).reshape_as(w)
    hybrid_error = _relative_error(w, hybrid)
    hybrid_bytes = base_bytes + residual.storage_nbytes
    budget_ok = hybrid_bytes <= dense_fp16_bytes * max_storage_fraction_of_fp16
    quality_ok = hybrid_error <= int4_error * (1.0 - min_hybrid_error_improvement)
    if budget_ok and quality_ok:
        return MultiExpertLatticeWeights(
            "shared_expert_lattice_plus_int4_residual", row16, col16,
            core_bank, residual, (experts, out_features, in_features),
            (tile_out, tile_in), (rank_out, rank_in), base_error,
            hybrid_error, int4_error, base_bytes, residual.storage_nbytes,
        )

    if retain_lattice_base_for_calibration:
        # Preserve the fitted shared bases even when the uncalibrated dense
        # residual fails the default storage/error gate. A later calibration-
        # aware planner can decide which residual tiles are actually useful.
        return MultiExpertLatticeWeights(
            "shared_expert_lattice_base_only", row16, col16, core_bank, None,
            (experts, out_features, in_features), (tile_out, tile_in),
            (rank_out, rank_in), base_error, base_error, int4_error,
            base_bytes, 0,
        )

    empty = torch.empty((0, 0, 0, 0, 0), dtype=torch.float16)
    return MultiExpertLatticeWeights(
        "int4_fallback", [], [], empty, int4_control,
        (experts, out_features, in_features), (tile_out, tile_in),
        (rank_out, rank_in), base_error, int4_error, int4_error,
        0, int4_control.storage_nbytes,
    )


def multi_expert_lattice_forward(
    inputs: torch.Tensor,
    expert_indices: Sequence[int] | torch.Tensor,
    lattice: MultiExpertLatticeWeights,
    routing_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute selected experts for batches or token sequences.

    Inputs may be [in], [batch,in], or [...,sequence/in dimensions,in].
    Expert indices may be [top_k], [...,top_k], or [flattened_tokens,top_k].
    Routing weights may be [top_k], [...,top_k], or [flattened_tokens,top_k].
    """
    if inputs.ndim < 1:
        raise ValueError("inputs must have at least one dimension")
    leading_shape = tuple(inputs.shape[:-1])
    squeeze = inputs.ndim == 1
    x = inputs.reshape(-1, inputs.shape[-1])
    experts, out_features, in_features = lattice.shape
    if x.shape[-1] != in_features:
        raise ValueError("input width does not match expert bank")
    batch = x.shape[0]

    indices = torch.as_tensor(expert_indices, dtype=torch.long).cpu()
    if indices.ndim == 1:
        if indices.numel() < 1:
            raise ValueError("at least one expert index is required")
        per_token_routing = False
    elif indices.ndim > 1 and tuple(indices.shape[:-1]) == leading_shape:
        indices = indices.reshape(batch, -1)
        per_token_routing = True
    elif indices.ndim == 2 and indices.shape[0] == batch and indices.shape[1] > 0:
        per_token_routing = True
    else:
        raise ValueError("expert_indices must be [top_k] or [...,top_k]")
    if torch.any(indices < 0) or torch.any(indices >= experts):
        raise IndexError("expert index outside expert bank")

    x = x.to(device="cpu", dtype=torch.float32).contiguous()
    tile_in = lattice.tile_shape[1]
    n_cols = in_features // tile_in
    from matrixflow_int4 import packed_int4_linear_groupwise

    input_latents = None
    if lattice.mode != "int4_fallback":
        input_latents = torch.stack([
            x[:, c*tile_in:(c+1)*tile_in] @ lattice.col_bases[c].float().T
            for c in range(n_cols)
        ], dim=1)

    if not per_token_routing:
        outputs = []
        for expert_id in indices.tolist():
            if lattice.mode == "int4_fallback":
                expert_q4 = _expert_residual_view(lattice.residual, expert_id, out_features)
                projected = packed_int4_linear_groupwise(x, expert_q4)
            else:
                cell_outputs = []
                for row, row_basis in enumerate(lattice.row_bases):
                    latent = torch.einsum(
                        "bci,coi->bo", input_latents,
                        lattice.cores[expert_id, row].float(),
                    )
                    cell_outputs.append(latent @ row_basis.float().T)
                projected = torch.cat(cell_outputs, dim=1)
                if lattice.residual is not None:
                    expert_q4 = _expert_residual_view(lattice.residual, expert_id, out_features)
                    projected = projected + packed_int4_linear_groupwise(x, expert_q4)
            outputs.append(projected)
        stacked = torch.stack(outputs, dim=1)
    else:
        batch, top_k = indices.shape
        if lattice.mode == "int4_fallback":
            stacked = torch.empty(batch, top_k, out_features, dtype=torch.float32)
            for expert_id in torch.unique(indices).tolist():
                batch_ids, topk_ids = torch.where(indices == expert_id)
                expert_q4 = _expert_residual_view(lattice.residual, expert_id, out_features)
                projected = packed_int4_linear_groupwise(x[batch_ids], expert_q4)
                stacked[batch_ids, topk_ids] = projected
        else:
            cell_outputs = []
            for row, row_basis in enumerate(lattice.row_bases):
                selected_cores = lattice.cores[indices, row].float()
                latent = torch.einsum(
                    "bci,bkcoi->bkco", input_latents, selected_cores
                ).sum(dim=2)
                cell_outputs.append(torch.einsum(
                    "bko,to->bkt", latent, row_basis.float()
                ))
            stacked = torch.cat(cell_outputs, dim=-1)
            if lattice.residual is not None:
                correction = torch.zeros_like(stacked)
                for expert_id in torch.unique(indices).tolist():
                    batch_ids, topk_ids = torch.where(indices == expert_id)
                    expert_q4 = _expert_residual_view(lattice.residual, expert_id, out_features)
                    projected = packed_int4_linear_groupwise(x[batch_ids], expert_q4)
                    correction[batch_ids, topk_ids] = projected
                stacked = stacked + correction

    if routing_weights is not None:
        weights = torch.as_tensor(routing_weights, dtype=torch.float32, device="cpu")
        if weights.ndim > 1 and tuple(weights.shape[:-1]) == leading_shape:
            weights = weights.reshape(batch, -1)
        if weights.ndim == 1:
            if weights.numel() != indices.shape[-1]:
                raise ValueError("routing_weights length must match selected expert count")
            weights = weights.view(1, -1, 1)
        elif weights.ndim == 2 and tuple(weights.shape) == (batch, indices.shape[-1]):
            weights = weights.unsqueeze(-1)
        else:
            raise ValueError("routing_weights must be [top_k] or [...,top_k]")
        result = (stacked * weights).sum(dim=1)
        if squeeze:
            return result.squeeze(0)
        return result.reshape(*leading_shape, out_features)

    if squeeze:
        return stacked.squeeze(0)
    return stacked.reshape(*leading_shape, indices.shape[-1], out_features)


def multi_expert_storage_report(lattice: MultiExpertLatticeWeights) -> dict:
    experts, out_features, in_features = lattice.shape
    fp16_bytes = experts * out_features * in_features * 2
    return {
        "mode": lattice.mode,
        "shape_expert_out_in": list(lattice.shape),
        "tile_out_in": list(lattice.tile_shape),
        "rank_out_in": list(lattice.ranks),
        "base_relative_error": lattice.base_relative_error,
        "selected_relative_error": lattice.selected_relative_error,
        "plain_int4_relative_error": lattice.int4_baseline_relative_error,
        "base_storage_bytes": lattice.base_storage_bytes,
        "residual_storage_bytes": lattice.residual_storage_bytes,
        "total_storage_bytes": lattice.storage_nbytes,
        "dense_fp16_bytes": fp16_bytes,
        "storage_ratio_vs_fp16": fp16_bytes / max(1, lattice.storage_nbytes),
        "shared_input_basis_bytes": sum(_bytes(t) for t in lattice.col_bases),
    }
