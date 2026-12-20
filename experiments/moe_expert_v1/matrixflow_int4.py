"""MatrixFlow grouped signed-INT4 weight tiles and streamed matrix-vector execution."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import torch


@dataclass
class PackedInt4Weights:
    packed: torch.Tensor
    scales: torch.Tensor
    shape: Tuple[int, int]
    group_size: int
    original_dtype: str

    @property
    def device(self) -> torch.device:
        return self.packed.device

    @property
    def storage_nbytes(self) -> int:
        return self.packed.numel() * self.packed.element_size() + self.scales.numel() * self.scales.element_size()


def _validate_weight(weight: torch.Tensor, group_size: int) -> None:
    if not isinstance(weight, torch.Tensor):
        raise TypeError("weight must be a torch.Tensor")
    if weight.ndim != 2:
        raise ValueError(f"weight must be rank 2 [out, in], got {tuple(weight.shape)}")
    if group_size <= 0 or group_size % 2:
        raise ValueError("group_size must be a positive even number")
    if weight.shape[1] % group_size:
        raise ValueError(f"in_features ({weight.shape[1]}) must be divisible by group_size ({group_size})")


def pack_signed_int4(weight: torch.Tensor, group_size: int = 128) -> PackedInt4Weights:
    """Symmetric row/group quantization to [-7, 7], then pack two nibbles per byte."""
    _validate_weight(weight, group_size)
    original_dtype = str(weight.dtype)
    out_features, in_features = weight.shape
    groups = in_features // group_size

    w = weight.detach().to(torch.float32).contiguous()
    grouped = w.view(out_features, groups, group_size)
    max_abs = grouped.abs().amax(dim=-1)
    scales = (max_abs / 7.0).clamp_min(torch.finfo(torch.float32).tiny)
    q = torch.round(grouped / scales.unsqueeze(-1)).clamp(-7, 7).to(torch.int8)

    # Even input index occupies low nibble; odd input index occupies high nibble.
    q_flat = q.reshape(out_features, in_features).to(torch.int16)
    low = torch.bitwise_and(q_flat[:, 0::2], 0x0F)
    high = torch.bitwise_left_shift(torch.bitwise_and(q_flat[:, 1::2], 0x0F), 4)
    packed = torch.bitwise_or(low, high).to(torch.uint8).contiguous()

    return PackedInt4Weights(
        packed=packed,
        scales=scales.to(torch.float16).contiguous(),
        shape=(out_features, in_features),
        group_size=group_size,
        original_dtype=original_dtype,
    )


def unpack_group(packed: torch.Tensor, group_index: int, group_size: int) -> torch.Tensor:
    """Decode one packed input group to signed int8 [out, group_size]."""
    if packed.ndim != 2 or packed.dtype != torch.uint8:
        raise TypeError("packed must be a rank-2 torch.uint8 tensor")
    if group_size <= 0 or group_size % 2:
        raise ValueError("group_size must be a positive even number")
    group_bytes = group_size // 2
    start, end = group_index * group_bytes, (group_index + 1) * group_bytes
    if start < 0 or end > packed.shape[1]:
        raise IndexError("group_index is outside the packed matrix")

    chunk = packed[:, start:end].to(torch.int16)
    low = torch.bitwise_and(chunk, 0x0F)
    high = torch.bitwise_and(torch.bitwise_right_shift(chunk, 4), 0x0F)
    interleaved = torch.stack((low, high), dim=-1).reshape(packed.shape[0], group_size)
    signed = torch.where(interleaved >= 8, interleaved - 16, interleaved)
    return signed.to(torch.int8)


def dequantize(packed_weights: PackedInt4Weights) -> torch.Tensor:
    """Materialize the full dequantized matrix; validation only."""
    out_features, in_features = packed_weights.shape
    groups = in_features // packed_weights.group_size
    pieces = []
    for group_index in range(groups):
        q = unpack_group(packed_weights.packed, group_index, packed_weights.group_size)
        scale = packed_weights.scales[:, group_index].to(torch.float32).unsqueeze(1)
        pieces.append(q.to(torch.float32) * scale)
    return torch.cat(pieces, dim=1).reshape(out_features, in_features)


def packed_int4_linear(inputs: torch.Tensor, packed_weights: PackedInt4Weights,
                       output_tile: int = 256) -> torch.Tensor:
    """Compute X @ W.T, unpacking only one input group/output tile at a time.

    Temporary decoded tiles use int8 and accumulation uses FP32. This portable
    PyTorch reference path avoids full-matrix expansion, but is not yet a fused
    native INT4 CUDA kernel.
    """
    if inputs.ndim == 1:
        inputs = inputs.unsqueeze(0)
        squeeze_output = True
    elif inputs.ndim == 2:
        squeeze_output = False
    else:
        raise ValueError("inputs must have shape [in] or [batch, in]")

    out_features, in_features = packed_weights.shape
    if inputs.shape[-1] != in_features:
        raise ValueError(f"input width {inputs.shape[-1]} does not match weight width {in_features}")
    if output_tile <= 0:
        raise ValueError("output_tile must be positive")
    if inputs.device != packed_weights.device:
        raise ValueError("inputs and packed weights must be on the same device")

    x = inputs.to(torch.float32)
    result = torch.zeros((x.shape[0], out_features), dtype=torch.float32, device=x.device)
    groups = in_features // packed_weights.group_size

    for group_index in range(groups):
        col_start = group_index * packed_weights.group_size
        col_end = col_start + packed_weights.group_size
        x_group = x[:, col_start:col_end]
        for row_start in range(0, out_features, output_tile):
            row_end = min(row_start + output_tile, out_features)
            q_tile = unpack_group(
                packed_weights.packed[row_start:row_end],
                group_index,
                packed_weights.group_size,
            ).to(torch.float32)
            scale_tile = packed_weights.scales[row_start:row_end, group_index].to(torch.float32)
            partial = x_group @ q_tile.transpose(0, 1)
            result[:, row_start:row_end] += partial * scale_tile.unsqueeze(0)

    return result.squeeze(0) if squeeze_output else result


def tensor_bytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def compare_outputs(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    ref = reference.detach().to(torch.float32)
    got = candidate.detach().to(torch.float32)
    if ref.shape != got.shape:
        raise ValueError(f"shape mismatch: reference={ref.shape}, candidate={got.shape}")
    diff = got - ref
    denominator = torch.linalg.vector_norm(ref).clamp_min(1e-12)
    cosine = torch.nn.functional.cosine_similarity(ref.reshape(1, -1), got.reshape(1, -1), dim=1).item()
    return {
        "max_abs_error": diff.abs().max().item(),
        "rmse": torch.sqrt(torch.mean(diff * diff)).item(),
        "relative_l2_error": (torch.linalg.vector_norm(diff) / denominator).item(),
        "cosine_similarity": cosine,
    }


def packed_int4_linear_groupwise(
    inputs: torch.Tensor,
    packed_weights: PackedInt4Weights,
) -> torch.Tensor:
    """Compute X @ W.T by decoding one complete input group across all rows.

    This avoids the inner Python output-tile loop used by packed_int4_linear().
    It uses a temporary [out_features, group_size] FP32 tile for each group,
    so it trades a modest amount of temporary memory for fewer dispatches.
    It is still a PyTorch reference path, not a fused native INT4 kernel.
    """
    if inputs.ndim == 1:
        inputs = inputs.unsqueeze(0)
        squeeze_output = True
    elif inputs.ndim == 2:
        squeeze_output = False
    else:
        raise ValueError("inputs must have shape [in_features] or [batch, in_features]")

    out_features, in_features = packed_weights.shape
    if inputs.shape[-1] != in_features:
        raise ValueError(
            f"input width {inputs.shape[-1]} does not match weight width {in_features}"
        )
    if inputs.device != packed_weights.device:
        raise ValueError("inputs and packed weights must be on the same device")

    x = inputs.to(torch.float32)
    result = torch.zeros(
        (x.shape[0], out_features), dtype=torch.float32, device=x.device
    )
    groups = in_features // packed_weights.group_size

    for group_index in range(groups):
        col_start = group_index * packed_weights.group_size
        col_end = col_start + packed_weights.group_size
        q_group = unpack_group(
            packed_weights.packed, group_index, packed_weights.group_size
        ).to(torch.float32)
        scale_group = packed_weights.scales[:, group_index].to(torch.float32)
        result += (
            x[:, col_start:col_end] @ q_group.transpose(0, 1)
        ) * scale_group.unsqueeze(0)

    return result.squeeze(0) if squeeze_output else result
