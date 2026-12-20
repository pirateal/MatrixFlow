"""Reversible nonlinear transforms over MatrixFlow's 4-bit state alphabet.

These are 4-bit symbols (0..15), not IEEE FP4 floating-point values and not
signed INT4 weights. Each axis transform is a triangular neighbour-coupling
shear. It is exactly invertible by reversing axis order and sweep direction.

The transform is lossless, not compression, and makes no speed claim.
"""
from __future__ import annotations

import torch


def _validate(states: torch.Tensor) -> None:
    if not isinstance(states, torch.Tensor) or states.ndim < 1:
        raise ValueError("states must be a non-scalar torch tensor")
    if states.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32,
                            torch.int64):
        raise ValueError("states must use an integer dtype")
    if states.numel() and (int(states.min()) < 0 or int(states.max()) > 15):
        raise ValueError("every FP4 state must be in the range 0..15")


def _coupling(value: torch.Tensor) -> torch.Tensor:
    # A bijective arithmetic permutation of Z16: gcd(5,16)=1.
    # It is nonlinear with respect to bitwise XOR.
    return (value.to(torch.int64) * 5 + 3) & 0xF


def transform_axis(states: torch.Tensor, axis: int) -> torch.Tensor:
    """Apply y[i] = x[i] XOR f(x[i-1]) along one axis, in descending order."""
    _validate(states)
    axis = axis % states.ndim
    out = states.to(torch.uint8).clone()
    if out.shape[axis] < 2:
        return out
    index = [slice(None)] * out.ndim
    previous = [slice(None)] * out.ndim
    for i in range(out.shape[axis] - 1, 0, -1):
        index[axis] = i
        previous[axis] = i - 1
        out[tuple(index)] = (out[tuple(index)].to(torch.int64) ^
                             _coupling(out[tuple(previous)])).to(torch.uint8)
    return out


def inverse_axis(states: torch.Tensor, axis: int) -> torch.Tensor:
    """Invert one triangular axis shear in ascending order."""
    _validate(states)
    axis = axis % states.ndim
    out = states.to(torch.uint8).clone()
    if out.shape[axis] < 2:
        return out
    index = [slice(None)] * out.ndim
    previous = [slice(None)] * out.ndim
    for i in range(1, out.shape[axis]):
        index[axis] = i
        previous[axis] = i - 1
        out[tuple(index)] = (out[tuple(index)].to(torch.int64) ^
                             _coupling(out[tuple(previous)])).to(torch.uint8)
    return out


def transform_lattice(states: torch.Tensor, axes: tuple[int, ...] | None = None) -> torch.Tensor:
    """Apply reversible neighbour coupling across the requested axes."""
    _validate(states)
    if axes is None:
        axes = tuple(range(states.ndim))
    normalized = tuple(a % states.ndim for a in axes)
    if len(set(normalized)) != len(normalized):
        raise ValueError("axes must not contain duplicates")
    out = states.to(torch.uint8).clone()
    for axis in normalized:
        out = transform_axis(out, axis)
    return out


def inverse_lattice(states: torch.Tensor, axes: tuple[int, ...] | None = None) -> torch.Tensor:
    """Recover the exact original lattice by reversing axis transform order."""
    _validate(states)
    if axes is None:
        axes = tuple(range(states.ndim))
    normalized = tuple(a % states.ndim for a in axes)
    if len(set(normalized)) != len(normalized):
        raise ValueError("axes must not contain duplicates")
    out = states.to(torch.uint8).clone()
    for axis in reversed(normalized):
        out = inverse_axis(out, axis)
    return out


def pack_nibbles(states: torch.Tensor) -> torch.Tensor:
    """Pack flattened 4-bit states, low nibble first; odd counts get zero padding."""
    _validate(states)
    flat = states.reshape(-1).to(torch.uint8)
    if flat.numel() % 2:
        flat = torch.cat((flat, torch.zeros(1, dtype=torch.uint8, device=flat.device)))
    return flat[0::2] | (flat[1::2] << 4)


def unpack_nibbles(packed: torch.Tensor, count: int) -> torch.Tensor:
    """Unpack exactly count 4-bit states from low-nibble-first bytes."""
    if packed.dtype != torch.uint8 or packed.ndim != 1:
        raise ValueError("packed must be a one-dimensional uint8 tensor")
    if count < 0 or count > packed.numel() * 2:
        raise ValueError("count is outside packed capacity")
    out = torch.empty(packed.numel() * 2, dtype=torch.uint8, device=packed.device)
    out[0::2] = packed & 0x0F
    out[1::2] = packed >> 4
    return out[:count]
