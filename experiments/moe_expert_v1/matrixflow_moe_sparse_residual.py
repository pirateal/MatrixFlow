"""Sparse block INT4 residual correction for the 5D expert lattice.

The shared-basis lattice provides the base approximation. This module ranks
expert/output-cell/input-cell residual tiles by energy and stores only the
most important tiles. At inference, only active residual tiles for selected
experts are gathered and evaluated.

This is a CPU reference. Its purpose is to establish numerical semantics,
storage accounting and sparsity policy before a GPU gather/contraction kernel.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from matrixflow_moe_lattice import MultiExpertLatticeWeights


@dataclass
class SparseBlockResidual:
    coordinates: torch.Tensor  # [N,3] int16: expert, output cell, input cell
    packed: torch.Tensor        # [N,tile_out,tile_in/2] uint8
    scales: torch.Tensor        # [N,tile_out,1] float16
    shape: tuple[int,int,int]
    tile_shape: tuple[int,int]
    total_blocks: int

    @property
    def storage_nbytes(self) -> int:
        return sum(t.numel() * t.element_size()
                   for t in (self.coordinates, self.packed, self.scales))

    @property
    def active_blocks(self) -> int:
        return int(self.coordinates.shape[0])

    @property
    def active_fraction(self) -> float:
        return self.active_blocks / max(1, self.total_blocks)


@dataclass
class SparseResidualPlan:
    mode: str
    base_lattice: MultiExpertLatticeWeights
    residual: SparseBlockResidual | None
    base_relative_error: float
    selected_relative_error: float
    int4_baseline_relative_error: float
    storage_nbytes: int
    fallback_weights: object | None = None
    selection_metric: str = "energy"
    calibration_relative_output_error: float | None = None
    int4_calibration_relative_output_error: float | None = None
    selected_score_fraction: float | None = None


def _relative_error(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    denominator = torch.linalg.vector_norm(reference).clamp_min(1e-12)
    return float((torch.linalg.vector_norm(reference - candidate) / denominator).item())


def reconstruct_lattice_base(lattice: MultiExpertLatticeWeights) -> torch.Tensor:
    """Reconstruct shared-basis base for analysis only, never for inference."""
    if lattice.mode == "int4_fallback" or not lattice.row_bases or not lattice.col_bases:
        raise ValueError("a shared-basis lattice representation is required")
    experts, out_features, in_features = lattice.shape
    tile_out, tile_in = lattice.tile_shape
    n_rows, n_cols = out_features // tile_out, in_features // tile_in
    base = torch.empty(experts, out_features, in_features, dtype=torch.float32)
    for expert in range(experts):
        for row, row_basis in enumerate(lattice.row_bases):
            for col, col_basis in enumerate(lattice.col_bases):
                tile = row_basis.float() @ lattice.cores[expert,row,col].float() @ col_basis.float()
                base[expert,
                     row*tile_out:(row+1)*tile_out,
                     col*tile_in:(col+1)*tile_in] = tile
    return base


def pack_sparse_block_residual(
    residual: torch.Tensor,
    tile_out: int,
    tile_in: int,
    keep_fraction: float,
    selection_scores: torch.Tensor | None = None,
) -> tuple[SparseBlockResidual, torch.Tensor]:
    """Retain top residual tiles by energy or caller-supplied utility scores."""
    from matrixflow_int4 import pack_signed_int4, dequantize
    if residual.ndim != 3 or not residual.is_floating_point():
        raise ValueError("residual must be floating-point [experts,out,in]")
    experts, out_features, in_features = residual.shape
    if tile_out <= 0 or tile_in <= 0:
        raise ValueError("tile dimensions must be positive")
    if out_features % tile_out or in_features % tile_in or tile_in % 2:
        raise ValueError("residual dimensions must divide into even-width tiles")
    if not 0 < keep_fraction <= 1:
        raise ValueError("keep_fraction must be in (0,1]")

    n_rows, n_cols = out_features // tile_out, in_features // tile_in
    total_blocks = experts * n_rows * n_cols
    if max(experts-1, n_rows-1, n_cols-1) > 32767:
        raise ValueError("int16 residual coordinates would overflow")

    source = residual.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if selection_scores is not None:
        scores = torch.as_tensor(selection_scores, dtype=torch.float64, device="cpu")
        expected = (experts, n_rows, n_cols)
        if tuple(scores.shape) != expected:
            raise ValueError(f"selection_scores must have shape {expected}")
        if not torch.isfinite(scores).all():
            raise ValueError("selection_scores must be finite")
    else:
        scores = None

    ranked = []
    for expert in range(experts):
        for row in range(n_rows):
            for col in range(n_cols):
                block = source[
                    expert,
                    row*tile_out:(row+1)*tile_out,
                    col*tile_in:(col+1)*tile_in,
                ]
                score = (
                    float(scores[expert, row, col])
                    if scores is not None
                    else float(torch.linalg.vector_norm(block).item())
                )
                ranked.append((score, expert, row, col, block))
    ranked.sort(key=lambda entry: (entry[0], -entry[1], -entry[2], -entry[3]), reverse=True)
    count = max(1, min(total_blocks, int(round(total_blocks * keep_fraction))))

    coordinates, packed_blocks, scale_blocks = [], [], []
    reconstruction = torch.zeros_like(source)
    for _, expert, row, col, block in ranked[:count]:
        q4 = pack_signed_int4(block, group_size=tile_in)
        coordinates.append((expert, row, col))
        packed_blocks.append(q4.packed)
        scale_blocks.append(q4.scales)
        reconstruction[
            expert,
            row*tile_out:(row+1)*tile_out,
            col*tile_in:(col+1)*tile_in,
        ] = dequantize(q4)

    sparse = SparseBlockResidual(
        coordinates=torch.tensor(coordinates, dtype=torch.int16),
        packed=torch.stack(packed_blocks),
        scales=torch.stack(scale_blocks),
        shape=(experts, out_features, in_features),
        tile_shape=(tile_out, tile_in),
        total_blocks=total_blocks,
    )
    return sparse, reconstruction


def _calibrated_output_relative_error(
    reference_weights: torch.Tensor,
    candidate_weights: torch.Tensor,
    calibration_inputs: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
) -> float:
    """Relative output L2 error over expert-specific calibration activations."""
    experts, out_features, in_features = reference_weights.shape
    x = torch.as_tensor(calibration_inputs, dtype=torch.float32, device="cpu")
    if x.ndim == 2:
        if x.shape[1] != in_features:
            raise ValueError("calibration input feature width mismatch")
        x = x.unsqueeze(0).expand(experts, -1, -1)
    elif x.ndim == 3:
        if tuple(x.shape[::2]) != (experts, in_features):
            # Explicit check below keeps the error easy to diagnose.
            if x.shape[0] != experts or x.shape[2] != in_features:
                raise ValueError("expert calibration inputs must be [experts,samples,in]")
    else:
        raise ValueError("calibration inputs must be [samples,in] or [experts,samples,in]")
    if x.shape[1] == 0:
        raise ValueError("at least one calibration sample is required")
    if sample_weights is None:
        weights = torch.ones(experts, x.shape[1], dtype=torch.float64)
    else:
        weights = torch.as_tensor(sample_weights, dtype=torch.float64, device="cpu")
        if weights.ndim == 1:
            if weights.numel() != x.shape[1]:
                raise ValueError("sample_weights length mismatch")
            weights = weights.unsqueeze(0).expand(experts, -1)
        if tuple(weights.shape) != (experts, x.shape[1]):
            raise ValueError("sample_weights must be [samples] or [experts,samples]")
        if torch.any(weights < 0) or not torch.isfinite(weights).all() or torch.any(weights.sum(1) <= 0):
            raise ValueError("sample_weights must be finite, non-negative and nonzero per expert")

    reference = reference_weights.detach().to(device="cpu", dtype=torch.float32)
    candidate = candidate_weights.detach().to(device="cpu", dtype=torch.float32)
    numerator = torch.zeros((), dtype=torch.float64)
    denominator = torch.zeros((), dtype=torch.float64)
    for expert in range(experts):
        ref_output = x[expert] @ reference[expert].T
        candidate_output = x[expert] @ candidate[expert].T
        w = weights[expert].unsqueeze(1)
        numerator += ((ref_output - candidate_output).double().square() * w).sum()
        denominator += (ref_output.double().square() * w).sum()
    return float(torch.sqrt(numerator / denominator.clamp_min(1e-24)))


def build_calibrated_sparse_residual_plan(
    weights: torch.Tensor,
    lattice: MultiExpertLatticeWeights,
    calibration_inputs: torch.Tensor,
    selection_metric: str = "quantization",
    sample_weights: torch.Tensor | None = None,
    max_relative_error: float = 0.10,
    max_calibration_output_error: float = 0.05,
    min_calibration_improvement_vs_int4: float = 0.05,
    max_storage_fraction_of_fp16: float = 0.75,
    keep_fractions=(0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0),
) -> SparseResidualPlan:
    """Build a sparse INT4 residual using calibration-aware tile importance.

    The shared 5D lattice is the base. Residual tiles are ranked by one of:
      energy       - coefficient norm (baseline);
      activation   - expected ||R_tile x_cell||^2;
      quantization - expected error reduction from storing Q4(R_tile).

    Candidate plans are checked against both weight-space error and actual
    calibration-output error. This is offline planning; inference remains the
    existing multi_expert_sparse_residual_forward path.
    """
    if weights.ndim != 3 or tuple(weights.shape) != tuple(lattice.shape):
        raise ValueError("weights must match lattice [experts,out,in] shape")
    if selection_metric not in ("energy", "activation", "quantization"):
        raise ValueError("selection_metric must be energy, activation or quantization")
    if not 0 <= max_relative_error < 1:
        raise ValueError("max_relative_error must be in [0,1)")
    if not 0 <= max_calibration_output_error < 1:
        raise ValueError("max_calibration_output_error must be in [0,1)")
    if not 0 <= min_calibration_improvement_vs_int4 < 1:
        raise ValueError("min_calibration_improvement_vs_int4 must be in [0,1)")
    if not 0 < max_storage_fraction_of_fp16 <= 1:
        raise ValueError("max_storage_fraction_of_fp16 must be in (0,1]")
    if not keep_fractions or any(not 0 < float(f) <= 1 for f in keep_fractions):
        raise ValueError("keep_fractions must contain values in (0,1]")

    from matrixflow_int4 import pack_signed_int4, dequantize
    from activation_aware_residual import activation_block_scores
    from quantization_aware_residual import quantization_aware_block_scores

    original = weights.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if lattice.mode == "int4_fallback":
        # The supplied lattice has already selected the format fallback.
        fallback_error = _calibrated_output_relative_error(
            original, dequantize(lattice.residual).reshape_as(original),
            calibration_inputs, sample_weights,
        )
        return SparseResidualPlan(
            "int4_fallback", lattice, None, lattice.base_relative_error,
            lattice.int4_baseline_relative_error, lattice.int4_baseline_relative_error,
            lattice.residual.storage_nbytes, lattice.residual,
            selection_metric, fallback_error, fallback_error, None,
        )

    base = reconstruct_lattice_base(lattice)
    residual_float = original - base
    tile_out, tile_in = lattice.tile_shape
    experts, out_features, in_features = original.shape
    n_rows, n_cols = out_features // tile_out, in_features // tile_in
    base_error = _relative_error(original, base)
    base_output_error = _calibrated_output_relative_error(
        original, base, calibration_inputs, sample_weights
    )

    int4 = pack_signed_int4(
        original.reshape(experts * out_features, in_features), group_size=tile_in
    )
    int4_reconstruction = dequantize(int4).reshape_as(original)
    int4_output_error = _calibrated_output_relative_error(
        original, int4_reconstruction, calibration_inputs, sample_weights
    )

    if selection_metric == "energy":
        scores = torch.empty(experts, n_rows, n_cols, dtype=torch.float64)
        for e in range(experts):
            for row in range(n_rows):
                for col in range(n_cols):
                    tile = residual_float[
                        e, row*tile_out:(row+1)*tile_out,
                        col*tile_in:(col+1)*tile_in
                    ]
                    scores[e, row, col] = tile.square().sum()
    elif selection_metric == "activation":
        scores = activation_block_scores(
            residual_float, calibration_inputs, tile_out, tile_in, sample_weights
        )
    else:
        scores = quantization_aware_block_scores(
            residual_float, calibration_inputs, tile_out, tile_in, sample_weights
        )

    dense_fp16_bytes = original.numel() * 2
    best = None
    if (
        base_error <= max_relative_error
        and base_output_error <= max_calibration_output_error
        and base_output_error <= int4_output_error * (1.0 - min_calibration_improvement_vs_int4)
        and lattice.base_storage_bytes <= dense_fp16_bytes * max_storage_fraction_of_fp16
    ):
        best = (
            lattice.base_storage_bytes, None, base_error, base_output_error, 0.0,
            "shared_lattice_base_only",
        )

    for fraction in keep_fractions:
        sparse, reconstruction = pack_sparse_block_residual(
            residual_float, tile_out, tile_in, float(fraction), selection_scores=scores
        )
        candidate = base + reconstruction
        weight_error = _relative_error(original, candidate)
        output_error = _calibrated_output_relative_error(
            original, candidate, calibration_inputs, sample_weights
        )
        total_bytes = lattice.base_storage_bytes + sparse.storage_nbytes
        score_total = float(scores.clamp_min(0).sum())
        chosen_coords = sparse.coordinates.long()
        chosen_scores = scores[
            chosen_coords[:, 0], chosen_coords[:, 1], chosen_coords[:, 2]
        ].clamp_min(0)
        score_fraction = (
            float(chosen_scores.sum()) / score_total if score_total > 0 else 0.0
        )
        quality_ok = (
            weight_error <= max_relative_error
            and output_error <= max_calibration_output_error
            and output_error <= int4_output_error * (1.0 - min_calibration_improvement_vs_int4)
        )
        storage_ok = total_bytes <= dense_fp16_bytes * max_storage_fraction_of_fp16
        if quality_ok and storage_ok and (best is None or total_bytes < best[0]):
            best = (
                total_bytes, sparse, weight_error, output_error, score_fraction,
                "shared_lattice_plus_sparse_block_int4",
            )

    if best is not None:
        total_bytes, sparse, weight_error, output_error, score_fraction, mode = best
        return SparseResidualPlan(
            mode, lattice, sparse, base_error, weight_error,
            lattice.int4_baseline_relative_error, total_bytes, None,
            selection_metric, output_error, int4_output_error, score_fraction,
        )

    return SparseResidualPlan(
        "int4_fallback", lattice, None, base_error,
        lattice.int4_baseline_relative_error, lattice.int4_baseline_relative_error,
        int4.storage_nbytes, int4, selection_metric, int4_output_error,
        int4_output_error, None,
    )


def apply_sparse_block_residual(
    inputs: torch.Tensor,
    residual: SparseBlockResidual,
    expert_id: int,
) -> torch.Tensor:
    """Apply only stored residual tiles belonging to one selected expert."""
    from matrixflow_int4 import PackedInt4Weights, packed_int4_linear_groupwise
    if inputs.ndim == 1:
        inputs = inputs.unsqueeze(0)
    if inputs.ndim != 2 or inputs.shape[-1] != residual.shape[2]:
        raise ValueError("inputs must have shape [batch,in_features]")
    experts, out_features, in_features = residual.shape
    if not 0 <= expert_id < experts:
        raise IndexError("expert id outside residual bank")
    tile_out, tile_in = residual.tile_shape
    output = torch.zeros(inputs.shape[0], out_features, dtype=torch.float32)
    active = torch.where(residual.coordinates[:,0].long() == expert_id)[0]
    for index in active.tolist():
        _, row, col = residual.coordinates[index].tolist()
        block_weights = PackedInt4Weights(
            packed=residual.packed[index],
            scales=residual.scales[index].reshape(tile_out, 1),
            shape=(tile_out, tile_in),
            group_size=tile_in,
            original_dtype="float32",
        )
        x_tile = inputs[:, col*tile_in:(col+1)*tile_in]
        correction = packed_int4_linear_groupwise(x_tile, block_weights)
        output[:, row*tile_out:(row+1)*tile_out] += correction
    return output


def build_sparse_residual_plan(
    weights: torch.Tensor,
    lattice: MultiExpertLatticeWeights,
    max_relative_error: float = 0.04,
    min_improvement: float = 0.10,
    max_storage_fraction_of_fp16: float = 0.75,
    keep_fractions=(0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0),
) -> SparseResidualPlan:
    """Choose base-only or the smallest sparse residual meeting error/storage goals."""
    if weights.ndim != 3 or tuple(weights.shape) != tuple(lattice.shape):
        raise ValueError("weights must match lattice [experts,out,in] shape")
    if not 0 <= max_relative_error < 1 or not 0 <= min_improvement < 1:
        raise ValueError("error limits must be in [0,1)")
    if not 0 < max_storage_fraction_of_fp16 <= 1:
        raise ValueError("storage fraction must be in (0,1]")
    from matrixflow_int4 import pack_signed_int4
    if lattice.mode == "int4_fallback":
        q4 = lattice.residual
        return SparseResidualPlan(
            "int4_fallback", lattice, None, lattice.base_relative_error,
            lattice.selected_relative_error, lattice.int4_baseline_relative_error,
            q4.storage_nbytes, q4,
        )
    if not keep_fractions or any(not 0 < float(f) <= 1 for f in keep_fractions):
        raise ValueError("keep_fractions must contain values in (0,1]")

    original = weights.detach().to(device="cpu", dtype=torch.float32).contiguous()
    base = reconstruct_lattice_base(lattice)
    base_error = _relative_error(original, base)
    int4_error = lattice.int4_baseline_relative_error
    dense_fp16_bytes = original.numel() * 2
    base_bytes = lattice.base_storage_bytes

    def base_view():
        return MultiExpertLatticeWeights(
            mode="shared_expert_lattice_base_only",
            row_bases=lattice.row_bases,
            col_bases=lattice.col_bases,
            cores=lattice.cores,
            residual=None,
            shape=lattice.shape,
            tile_shape=lattice.tile_shape,
            ranks=lattice.ranks,
            base_relative_error=base_error,
            selected_relative_error=base_error,
            int4_baseline_relative_error=int4_error,
            base_storage_bytes=base_bytes,
            residual_storage_bytes=0,
        )

    if base_error <= max_relative_error and base_error <= int4_error * (1-min_improvement):
        return SparseResidualPlan(
            "shared_lattice_base_only", base_view(), None,
            base_error, base_error, int4_error, base_bytes,
        )

    residual_float = original - base
    best = None
    tile_out, tile_in = lattice.tile_shape
    for fraction in keep_fractions:
        sparse, residual_reconstruction = pack_sparse_block_residual(
            residual_float, tile_out, tile_in, float(fraction)
        )
        error = _relative_error(original, base + residual_reconstruction)
        total_bytes = base_bytes + sparse.storage_nbytes
        quality_ok = (
            error <= max_relative_error
            and error <= int4_error * (1-min_improvement)
        )
        storage_ok = total_bytes <= dense_fp16_bytes * max_storage_fraction_of_fp16
        if quality_ok and storage_ok and (best is None or total_bytes < best[0]):
            best = (total_bytes, sparse, error)
    if best is None:
        flat = original.reshape(original.shape[0] * original.shape[1], original.shape[2])
        q4 = pack_signed_int4(flat, group_size=tile_in)
        return SparseResidualPlan(
            "int4_fallback", lattice, None, base_error, int4_error,
            int4_error, q4.storage_nbytes, q4,
        )

    total_bytes, sparse, error = best
    return SparseResidualPlan(
        "shared_lattice_plus_sparse_block_int4",
        base_view(), sparse, base_error, error, int4_error, total_bytes,
    )


def _base_forward(
    inputs: torch.Tensor,
    indices: torch.Tensor,
    lattice: MultiExpertLatticeWeights,
    per_token: bool,
) -> torch.Tensor:
    """Sequence-aware CPU contraction through the shared lattice bases."""
    if lattice.mode == "int4_fallback":
        raise ValueError("sparse residual inference requires shared lattice bases")
    batch = inputs.shape[0]
    _, out_features, in_features = lattice.shape
    tile_in = lattice.tile_shape[1]
    n_cols = in_features // tile_in
    z = torch.stack([
        inputs[:, col*tile_in:(col+1)*tile_in] @ lattice.col_bases[col].float().T
        for col in range(n_cols)
    ], dim=1)

    if per_token:
        row_outputs = []
        for row, row_basis in enumerate(lattice.row_bases):
            selected_cores = lattice.cores[indices, row].float()
            latent = torch.einsum("bci,bkcoi->bkco", z, selected_cores).sum(dim=2)
            row_outputs.append(torch.einsum("bko,to->bkt", latent, row_basis.float()))
        return torch.cat(row_outputs, dim=-1)

    expert_outputs = []
    for expert_id in indices.tolist():
        row_outputs = []
        for row, row_basis in enumerate(lattice.row_bases):
            latent = torch.einsum(
                "bci,coi->bo", z, lattice.cores[expert_id,row].float()
            )
            row_outputs.append(latent @ row_basis.float().T)
        expert_outputs.append(torch.cat(row_outputs, dim=1))
    return torch.stack(expert_outputs, dim=1)


def multi_expert_sparse_residual_forward(
    inputs: torch.Tensor,
    expert_indices,
    plan: SparseResidualPlan,
    routing_weights=None,
) -> torch.Tensor:
    """Run sparse residual MoE projections for batches and token sequences."""
    if plan.mode not in (
        "shared_lattice_base_only",
        "shared_lattice_plus_sparse_block_int4",
        "int4_fallback",
    ):
        raise ValueError("unsupported sparse residual plan")
    if inputs.ndim < 1:
        raise ValueError("inputs must have at least one dimension")

    leading_shape = tuple(inputs.shape[:-1])
    squeeze = inputs.ndim == 1
    x = inputs.reshape(-1, inputs.shape[-1]).to(device="cpu", dtype=torch.float32).contiguous()
    batch = x.shape[0]
    experts, out_features, _ = plan.base_lattice.shape
    indices = torch.as_tensor(expert_indices, dtype=torch.long, device="cpu")

    if indices.ndim == 1 and indices.numel() > 0:
        per_token = False
    elif indices.ndim > 1 and tuple(indices.shape[:-1]) == leading_shape:
        indices = indices.reshape(batch, -1)
        per_token = True
    elif indices.ndim == 2 and indices.shape[0] == batch and indices.shape[1] > 0:
        per_token = True
    else:
        raise ValueError("expert_indices must be [top_k] or [...,top_k]")
    if torch.any(indices < 0) or torch.any(indices >= experts):
        raise IndexError("expert index outside lattice bank")

    if plan.mode == "int4_fallback":
        from matrixflow_int4 import PackedInt4Weights, packed_int4_linear_groupwise
        q4_bank = plan.fallback_weights
        if q4_bank is None:
            raise ValueError("INT4 fallback plan is missing packed weights")
        outputs = torch.empty(batch, indices.shape[-1], out_features, dtype=torch.float32)
        if per_token:
            for expert_id in torch.unique(indices).tolist():
                batch_ids, topk_ids = torch.where(indices == expert_id)
                start = expert_id * out_features
                q4 = PackedInt4Weights(
                    packed=q4_bank.packed[start:start+out_features],
                    scales=q4_bank.scales[start:start+out_features],
                    shape=(out_features, x.shape[-1]),
                    group_size=q4_bank.group_size,
                    original_dtype=q4_bank.original_dtype,
                )
                outputs[batch_ids, topk_ids] = packed_int4_linear_groupwise(x[batch_ids], q4)
        else:
            for position, expert_id in enumerate(indices.tolist()):
                start = expert_id * out_features
                q4 = PackedInt4Weights(
                    packed=q4_bank.packed[start:start+out_features],
                    scales=q4_bank.scales[start:start+out_features],
                    shape=(out_features, x.shape[-1]),
                    group_size=q4_bank.group_size,
                    original_dtype=q4_bank.original_dtype,
                )
                outputs[:, position] = packed_int4_linear_groupwise(x, q4)
    else:
        outputs = _base_forward(x, indices, plan.base_lattice, per_token)
        if outputs.ndim == 2:
            outputs = outputs.unsqueeze(0)
        else:
            outputs = outputs.clone()

        if plan.residual is not None:
            if per_token:
                for expert_id in torch.unique(indices).tolist():
                    batch_ids, topk_ids = torch.where(indices == expert_id)
                    correction = apply_sparse_block_residual(
                        x[batch_ids], plan.residual, expert_id
                    )
                    outputs[batch_ids, topk_ids] += correction
            else:
                for expert_id in torch.unique(indices).tolist():
                    correction = apply_sparse_block_residual(x, plan.residual, expert_id)
                    for k, selected_id in enumerate(indices.tolist()):
                        if selected_id == expert_id:
                            outputs[:,k] += correction

    if routing_weights is not None:
        weights = torch.as_tensor(routing_weights, dtype=outputs.dtype, device="cpu")
        if weights.ndim > 1 and tuple(weights.shape[:-1]) == leading_shape:
            weights = weights.reshape(batch, -1)
        if weights.ndim == 1:
            if weights.numel() != indices.shape[-1]:
                raise ValueError("routing weights length mismatch")
            weights = weights.view(1, -1, 1)
        elif weights.ndim == 2 and tuple(weights.shape) == (batch, indices.shape[-1]):
            weights = weights.unsqueeze(-1)
        else:
            raise ValueError("routing_weights must be [top_k] or [...,top_k]")
        result = (outputs * weights).sum(dim=1)
        return result.squeeze(0) if squeeze else result.reshape(*leading_shape, out_features)

    if squeeze:
        return outputs.squeeze(0)
    return outputs.reshape(*leading_shape, indices.shape[-1], out_features)


def sparse_residual_storage_report(
    plan: SparseResidualPlan,
    reference: torch.Tensor,
) -> dict:
    fp16_bytes = reference.numel() * 2
    residual = plan.residual
    return {
        "mode": plan.mode,
        "base_relative_error": plan.base_relative_error,
        "selected_relative_error": plan.selected_relative_error,
        "plain_int4_relative_error": plan.int4_baseline_relative_error,
        "base_storage_bytes": plan.base_lattice.base_storage_bytes if plan.mode != "int4_fallback" else 0,
        "sparse_residual_storage_bytes": residual.storage_nbytes if residual else 0,
        "fallback_int4_storage_bytes": plan.fallback_weights.storage_nbytes if plan.fallback_weights is not None else 0,
        "total_storage_bytes": plan.storage_nbytes,
        "dense_fp16_bytes": fp16_bytes,
        "storage_ratio_vs_fp16": fp16_bytes / max(1, plan.storage_nbytes),
        "active_residual_blocks": residual.active_blocks if residual else 0,
        "total_residual_blocks": residual.total_blocks if residual else 0,
        "active_residual_fraction": residual.active_fraction if residual else 0.0,
    }
