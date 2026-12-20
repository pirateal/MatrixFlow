"""Activation-aware sparse residual fields for MatrixFlow's expert lattice."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from matrixflow_int4 import pack_signed_int4
from matrixflow_moe_sparse_residual import SparseBlockResidual

@dataclass
class ActivationResidualSelection:
    residual: SparseBlockResidual
    scores: torch.Tensor
    selected_score_fraction: float
    total_score: float

def activation_block_scores(residual, calibration_inputs, tile_out, tile_in, sample_weights=None):
    """Score each block by E_x ||R[e,r,c] x[c]||^2."""
    if residual.ndim != 3 or not residual.is_floating_point():
        raise ValueError("residual must be floating [experts,out,in]")
    experts, out_features, in_features = residual.shape
    if tile_out <= 0 or tile_in <= 0 or out_features % tile_out or in_features % tile_in:
        raise ValueError("tile dimensions must divide residual shape")
    x = torch.as_tensor(calibration_inputs, dtype=torch.float32, device="cpu")
    if x.ndim == 2:
        if x.shape[1] != in_features: raise ValueError("calibration input feature mismatch")
        x = x.unsqueeze(0).expand(experts, -1, -1)
    elif x.ndim == 3:
        if x.shape[0] != experts or x.shape[2] != in_features:
            raise ValueError("expert inputs must be [experts,samples,in]")
    else:
        raise ValueError("calibration inputs must be [samples,in] or [experts,samples,in]")
    if x.shape[1] == 0: raise ValueError("at least one sample is required")
    weights = None
    if sample_weights is not None:
        weights = torch.as_tensor(sample_weights, dtype=torch.float64, device="cpu")
        if weights.ndim == 1:
            if weights.numel() != x.shape[1]: raise ValueError("sample weight length mismatch")
            weights = weights.unsqueeze(0).expand(experts, -1)
        elif tuple(weights.shape) != (experts, x.shape[1]):
            raise ValueError("sample weights must be [samples] or [experts,samples]")
        if torch.any(weights < 0) or not torch.isfinite(weights).all():
            raise ValueError("sample weights must be finite and nonnegative")
        if torch.any(weights.sum(dim=1) <= 0): raise ValueError("each expert needs positive sample weight")
    r = residual.detach().to(device="cpu", dtype=torch.float32)
    scores = torch.zeros(experts, out_features // tile_out, in_features // tile_in, dtype=torch.float64)
    for e in range(experts):
        for ro in range(scores.shape[1]):
            os = slice(ro * tile_out, (ro + 1) * tile_out)
            for ci in range(scores.shape[2]):
                ins = slice(ci * tile_in, (ci + 1) * tile_in)
                delta = x[e, :, ins] @ r[e, os, ins].T
                energy = delta.square().sum(dim=1).double()
                if weights is None: scores[e, ro, ci] = energy.mean()
                else: scores[e, ro, ci] = (energy * weights[e]).sum() / weights[e].sum()
    return scores

def pack_activation_aware_residual(residual, calibration_inputs, tile_out, tile_in,
                                   keep_fraction, sample_weights=None):
    """Select top blocks by activation impact and pack as signed INT4."""
    if not 0 < keep_fraction <= 1: raise ValueError("keep_fraction must be in (0,1]")
    scores = activation_block_scores(residual, calibration_inputs, tile_out, tile_in, sample_weights)
    experts, out_features, in_features = residual.shape
    n_rows, n_cols = scores.shape[1:]
    total = experts * n_rows * n_cols
    count = max(1, min(total, round(total * keep_fraction)))
    flat = scores.reshape(-1)
    selected = torch.argsort(flat, descending=True, stable=True)[:count]
    source = residual.detach().to(device="cpu", dtype=torch.float32).contiguous()
    coords, packed, scales = [], [], []
    chosen_energy = 0.0
    for idx in selected.tolist():
        e = idx // (n_rows * n_cols)
        row, col = divmod(idx % (n_rows * n_cols), n_cols)
        block = source[e, row*tile_out:(row+1)*tile_out, col*tile_in:(col+1)*tile_in]
        q = pack_signed_int4(block, group_size=tile_in)
        coords.append((e, row, col)); packed.append(q.packed); scales.append(q.scales)
        chosen_energy += float(flat[idx])
    sparse = SparseBlockResidual(
        coordinates=torch.tensor(coords, dtype=torch.int16), packed=torch.stack(packed),
        scales=torch.stack(scales), shape=(experts,out_features,in_features),
        tile_shape=(tile_out,tile_in), total_blocks=total)
    total_energy = float(flat.sum())
    return ActivationResidualSelection(sparse, scores, chosen_energy/max(total_energy,1e-30), total_energy)
