"""Thermal-diffusion workload mapped onto MatrixFlow's 4x3 FP4 NPU.

T_next = 0.5*T_center + 0.125*(left+right+up+down), the explicit 2D
heat equation with r=alpha*dt/dx^2=1/8. The FP4 scaling makes the
coefficients exact products: (T/2)*1.0 at centre, (T/4)*0.5 per neighbour.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import sqrt
from typing import Sequence
from matrixflow_fp4_dot16_reference import DotResult, decode_e2m1, dot16, pack_lanes

GRID_W, GRID_H = 4, 3
PE_COUNT = GRID_W * GRID_H
LANES = 16
DIFFUSION_R = 0.125
FP4_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@dataclass(frozen=True)
class ThermalCase:
    x: int
    y: int
    activations: tuple[int, ...]
    weights: tuple[int, ...]
    result: DotResult

    @property
    def next_temperature(self) -> float:
        return self.result.accum_q2 / 4.0


def encode_fp4(value: float) -> int:
    """Round to finite E2M1, nearest/ties-to-even, saturating at +/-6."""
    if abs(value) > 6.0:
        value = 6.0 if value > 0 else -6.0
    magnitude = abs(float(value))
    index = min(range(8), key=lambda i: (abs(magnitude - FP4_MAGNITUDES[i]), i & 1))
    return 0 if index == 0 else index | (0x8 if value < 0 else 0)


def decode_fp4(code: int) -> float:
    if not 0 <= code < 16:
        raise ValueError("FP4 code must be in [0, 15]")
    return decode_e2m1(code) / 2.0


def neighbour_indices(x: int, y: int, width: int = GRID_W,
                      height: int = GRID_H) -> tuple[int, int, int, int, int]:
    """Return centre, left, right, up, down; clamp edges for zero-flux boundaries."""
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError("cell coordinate is outside the grid")
    return (
        y * width + x,
        y * width + max(x - 1, 0),
        y * width + min(x + 1, width - 1),
        max(y - 1, 0) * width + x,
        min(y + 1, height - 1) * width + x,
    )


def build_step_cases(state: Sequence[float], width: int = GRID_W,
                     height: int = GRID_H) -> tuple[list[ThermalCase], list[float]]:
    """Build one independent 16-lane FP4 dot-product for every grid cell."""
    if len(state) != width * height:
        raise ValueError(f"expected {width * height} temperature cells")
    cases: list[ThermalCase] = []
    next_state: list[float] = []
    weights = (0x2, 0x1, 0x1, 0x1, 0x1) + (0,) * (LANES - 5)
    for y in range(height):
        for x in range(width):
            ids = neighbour_indices(x, y, width, height)
            scaled = (
                state[ids[0]] / 2.0,
                state[ids[1]] / 4.0,
                state[ids[2]] / 4.0,
                state[ids[3]] / 4.0,
                state[ids[4]] / 4.0,
            )
            activations = tuple(encode_fp4(v) for v in scaled) + (0,) * (LANES - 5)
            result = dot16(activations, weights)
            cases.append(ThermalCase(x, y, activations, weights, result))
            next_state.append(result.accum_q2 / 4.0)
    return cases, next_state


def fp32_step(state: Sequence[float], width: int = GRID_W,
              height: int = GRID_H) -> list[float]:
    """IEEE binary32 reference step using the identical boundary convention."""
    if len(state) != width * height:
        raise ValueError(f"expected {width * height} temperature cells")
    out: list[float] = []
    for y in range(height):
        for x in range(width):
            c, l, r, u, d = neighbour_indices(x, y, width, height)
            centre_term = _float32(0.5 * _float32(state[c]))
            neighbour_sum = 0.0
            for index in (l, r, u, d):
                neighbour_sum = _float32(neighbour_sum + _float32(state[index]))
            neighbour_term = _float32(DIFFUSION_R * neighbour_sum)
            out.append(_float32(centre_term + neighbour_term))
    return out


def _float32(value: float) -> float:
    import struct
    return struct.unpack("!f", struct.pack("!f", float(value)))[0]


def initial_temperature(width: int = GRID_W, height: int = GRID_H,
                        hot_value: float = 12.0) -> list[float]:
    if width < 2 or height < 2:
        raise ValueError("thermal grid must be at least 2x2")
    if not 0.0 <= hot_value <= 12.0:
        raise ValueError("hot_value must be between 0 and 12 normalized units")
    values = [0.0] * (width * height)
    values[(height // 2) * width + (width // 2 - 1)] = float(hot_value)
    return values


def max_abs_error(actual: Sequence[float], reference: Sequence[float]) -> float:
    if len(actual) != len(reference):
        raise ValueError("arrays must have equal lengths")
    return max((abs(float(a) - float(b)) for a, b in zip(actual, reference)), default=0.0)


def rmse(actual: Sequence[float], reference: Sequence[float]) -> float:
    if len(actual) != len(reference):
        raise ValueError("arrays must have equal lengths")
    if not actual:
        return 0.0
    return sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(actual, reference)) / len(actual))


def format_grid(state: Sequence[float], width: int = GRID_W,
                height: int = GRID_H) -> str:
    if len(state) != width * height:
        raise ValueError(f"expected {width * height} temperature cells")
    return "\n".join(
        " ".join(f"{float(state[y * width + x]):6.2f}" for x in range(width))
        for y in range(height)
    )


def pack_case(case: ThermalCase) -> tuple[int, int]:
    return pack_lanes(case.activations), pack_lanes(case.weights)
