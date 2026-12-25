"""Two-layer recurrent FP4 lattice reference.

Both layers read a single immutable pair of old-state banks. Each layer
computes a 16-cell stencil plus cross-layer feedback, rounds through the
existing E2M1 dot16 operator, and commits only after both layers finish.
This is a deterministic software architecture model, not RTL yet.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from matrixflow_fp4_dot16_reference import dot16

WIDTH = 4
HEIGHT = 4
CELLS = WIDTH * HEIGHT
ZERO = 0x0
# Lane order: own centre, own L/R/U/D, then other-layer centre/L/R/U/D.
# Layer A and B intentionally use different signed directional transforms.
LAYER_A_WEIGHTS = (0x2, 0x9, 0x1, 0x9, 0x1,
                   0x1, 0x9, 0x2, 0x1, 0x9) + (ZERO,) * 6
LAYER_B_WEIGHTS = (0x2, 0x1, 0x9, 0x1, 0x9,
                   0x9, 0x2, 0x1, 0x9, 0x1) + (ZERO,) * 6


@dataclass(frozen=True)
class LayerMetrics:
    dot_products: int
    active_products: int
    lane_slots: int
    local_reads: int
    cross_layer_reads: int


@dataclass(frozen=True)
class TimestepMetrics:
    layer_a: LayerMetrics
    layer_b: LayerMetrics
    state_bank_commits: int
    external_intermediate_reads: int


@dataclass(frozen=True)
class TimestepResult:
    layer_a: tuple[int, ...]
    layer_b: tuple[int, ...]
    metrics: TimestepMetrics


class TwoLayerNeuralLattice:
    """Two coupled 4x4 FP4 layers with snapshot reads and atomic timestep commit."""

    def __init__(self, layer_a: Iterable[int], layer_b: Iterable[int]):
        self.layer_a = self._validate(layer_a, "layer_a")
        self.layer_b = self._validate(layer_b, "layer_b")
        self.steps_completed = 0

    @staticmethod
    def _validate(values: Iterable[int], name: str) -> list[int]:
        result = list(values)
        if len(result) != CELLS:
            raise ValueError(f"{name} must contain exactly {CELLS} FP4 codes")
        if any(not isinstance(v, int) or not 0 <= v < 16 for v in result):
            raise ValueError(f"{name} values must be four-bit E2M1 codes")
        return result

    @staticmethod
    def _idx(x: int, y: int) -> int:
        return y * WIDTH + x

    @staticmethod
    def _sample(state: list[int], x: int, y: int, dx: int, dy: int) -> int:
        nx, ny = x + dx, y + dy
        if nx < 0 or nx >= WIDTH or ny < 0 or ny >= HEIGHT:
            return state[TwoLayerNeuralLattice._idx(x, y)]
        return state[TwoLayerNeuralLattice._idx(nx, ny)]

    @classmethod
    def _lanes(cls, own: list[int], other: list[int], x: int, y: int) -> tuple[int, ...]:
        own_stencil = (
            own[cls._idx(x, y)],
            cls._sample(own, x, y, -1, 0),
            cls._sample(own, x, y, 1, 0),
            cls._sample(own, x, y, 0, -1),
            cls._sample(own, x, y, 0, 1),
        )
        other_stencil = (
            other[cls._idx(x, y)],
            cls._sample(other, x, y, -1, 0),
            cls._sample(other, x, y, 1, 0),
            cls._sample(other, x, y, 0, -1),
            cls._sample(other, x, y, 0, 1),
        )
        return own_stencil + other_stencil + (ZERO,) * 6

    @classmethod
    def _compute_layer(
        cls, own: list[int], other: list[int], weights: tuple[int, ...]
    ) -> list[int]:
        output = [ZERO] * CELLS
        for y in range(HEIGHT):
            for x in range(WIDTH):
                lanes = cls._lanes(own, other, x, y)
                output[cls._idx(x, y)] = dot16(lanes, weights).fp4_result
        return output

    def step(self) -> TimestepResult:
        # Both outputs are calculated from the same old A/B snapshot.
        old_a, old_b = self.layer_a, self.layer_b
        next_a = self._compute_layer(old_a, old_b, LAYER_A_WEIGHTS)
        next_b = self._compute_layer(old_b, old_a, LAYER_B_WEIGHTS)

        # Atomic logical commit: neither layer sees the other's new state early.
        self.layer_a, self.layer_b = next_a, next_b
        self.steps_completed += 1
        layer_metrics = LayerMetrics(
            dot_products=CELLS,
            active_products=CELLS * 10,
            lane_slots=CELLS * 16,
            local_reads=CELLS * 5,
            cross_layer_reads=CELLS * 5,
        )
        return TimestepResult(
            tuple(next_a),
            tuple(next_b),
            TimestepMetrics(
                layer_a=layer_metrics,
                layer_b=layer_metrics,
                state_bank_commits=2,
                external_intermediate_reads=0,
            ),
        )

    def run(self, steps: int) -> tuple[TimestepResult, ...]:
        if not isinstance(steps, int) or not 1 <= steps <= 256:
            raise ValueError("steps must be an integer from 1 to 256")
        return tuple(self.step() for _ in range(steps))


def seed_demo() -> TwoLayerNeuralLattice:
    a = [ZERO] * CELLS
    b = [ZERO] * CELLS
    a[5], a[10] = 0x4, 0x2
    b[6], b[9] = 0x2, 0x4
    return TwoLayerNeuralLattice(a, b)


def format_grid(state: Iterable[int]) -> str:
    values = list(state)
    if len(values) != CELLS:
        raise ValueError(f"grid must contain exactly {CELLS} values")
    return "\\n".join(
        " ".join(f"{values[y * WIDTH + x]:X}" for x in range(WIDTH))
        for y in range(HEIGHT)
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    machine = seed_demo()
    history = machine.run(args.steps)
    print("MatrixFlow two-layer recurrent FP4 lattice")
    print(f"steps={len(history)} layers=2 cells_per_layer={CELLS}")
    print("Layer A final FP4 codes:")
    print(format_grid(machine.layer_a))
    print("Layer B final FP4 codes:")
    print(format_grid(machine.layer_b))
    print(f"dot_products={2 * CELLS * len(history)}")
    print(f"active_lane_products={2 * CELLS * 10 * len(history)}")
    print("external_intermediate_reads=0 (reference-model accounting)")
    print("Note: software architecture model; no RTL or speedup claim yet.")
